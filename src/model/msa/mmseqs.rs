//! ColabFold-compatible MMseqs2 ticket API. One protein per job, no templates.
use super::{Alignment, MAX_BYTES};
use crate::task::{Event, Progress};
use flate2::read::GzDecoder;
use serde::Deserialize;
use std::{
    io::{self, Read},
    thread,
    time::{Duration, Instant},
};
use ureq::{
    Agent, Body, Timeout,
    http::{Method, Response},
};

// Each operation gets its own retry budget, including reads of the response body.
const RETRY_DELAYS_SECS: [u64; 2] = [2, 4];
const POLL_LIMIT: Duration = Duration::from_secs(30 * 60);

#[derive(Deserialize)]
struct Ticket {
    #[serde(default)]
    id: String,
    status: String,
}

fn body(response: Result<Response<Body>, ureq::Error>) -> io::Result<Body> {
    let response = response.map_err(ureq::Error::into_io)?;
    if !response.status().is_success() {
        return Err(io::Error::other(format!(
            "MMseqs2 HTTP {}",
            response.status()
        )));
    }
    Ok(response.into_body())
}

fn ticket(mut body: Body) -> io::Result<Ticket> {
    let data = body
        .with_config()
        .limit(16 * 1024)
        .read_to_vec()
        .map_err(ureq::Error::into_io)?;
    let ticket: Ticket = serde_json::from_slice(&data)
        .map_err(|e| io::Error::other(format!("Invalid MMseqs2 ticket: {e}")))?;
    match ticket.status.as_str() {
        "RUNNING" | "PENDING" | "UNKNOWN" | "COMPLETE" => Ok(ticket),
        status => Err(io::Error::other(format!("MMseqs2 returned {status}"))),
    }
}

fn wait(progress: &Progress, seconds: u64) -> io::Result<()> {
    for _ in 0..seconds * 10 {
        thread::sleep(Duration::from_millis(100));
        progress.check()?;
    }
    Ok(())
}

fn retry<T>(
    method: Method,
    mut backoff: impl FnMut(u64) -> io::Result<()>,
    mut request: impl FnMut() -> io::Result<T>,
) -> io::Result<T> {
    let mut delays = RETRY_DELAYS_SECS.into_iter();
    loop {
        // Recover typed ureq errors even when they came through the archive's Read.
        let error = match request() {
            Ok(value) => return Ok(value),
            Err(e) => ureq::Error::from(e),
        };
        // A POST may already have created a ticket if its response times out.
        match error {
            ureq::Error::Timeout(Timeout::Connect | Timeout::Resolve) => {}
            ureq::Error::Timeout(_) if method == Method::GET => {}
            ureq::Error::Io(ref e)
                if method == Method::GET && e.kind() == io::ErrorKind::TimedOut => {}
            ureq::Error::Io(e) => return Err(e),
            _ => return Err(io::Error::other(format!("MMseqs2 request failed: {error}"))),
        }
        let Some(seconds) = delays.next() else {
            return Err(io::Error::new(
                io::ErrorKind::TimedOut,
                format!(
                    "MMseqs2 {method} failed after {} attempts: {error}",
                    RETRY_DELAYS_SECS.len() + 1
                ),
            ));
        };
        backoff(seconds)?;
    }
}

pub(super) fn fetch(
    server: &str,
    query: &str,
    chain: char,
    progress: &Progress,
) -> io::Result<Alignment> {
    let report = |stage: &str| {
        progress.report(Event::Msa {
            chain,
            stage: stage.into(),
        })
    };
    let backoff = |seconds| {
        report(&format!("MMseqs2 timeout, retrying in {seconds} s"))?;
        wait(progress, seconds)
    };
    let config = Agent::config_builder()
        .user_agent(concat!(
            "patinae-af3/",
            env!("CARGO_PKG_VERSION"),
            " (https://github.com/zmactep/patinae-af3)"
        ))
        .max_redirects(0)
        .timeout_connect(Some(Duration::from_secs(8)))
        .timeout_global(Some(Duration::from_secs(30)))
        .build();
    let agent = Agent::new_with_config(config);
    let fasta = format!(">101\n{query}\n");
    let Ticket { id, mut status } = retry(Method::POST, backoff, || {
        report("Submitting to MMseqs2")?;
        ticket(body(
            agent
                .post(format!("{server}/ticket/msa"))
                .send_form([("q", fasta.as_str()), ("mode", "env")]),
        )?)
    })?;
    // Only the submission supplies the ID used for polling and downloading.
    if id.is_empty()
        || !id
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || b"-_".contains(&b))
    {
        return Err(io::Error::other("Invalid MMseqs2 ticket ID"));
    }
    let start = Instant::now();
    while status != "COMPLETE" {
        report(if status == "RUNNING" {
            "MMseqs2 running"
        } else {
            "Waiting for MMseqs2"
        })?;
        wait(progress, 5)?;
        status = retry(Method::GET, backoff, || {
            if start.elapsed() >= POLL_LIMIT {
                return Err(io::Error::other("MMseqs2 timed out after 30 minutes"));
            }
            report("Checking MMseqs2 status")?;
            ticket(body(agent.get(format!("{server}/ticket/{id}")).call())?)
        })?
        .status;
    }
    retry(Method::GET, backoff, || {
        report("Downloading MMseqs2 result")?;
        let result = body(agent.get(format!("{server}/result/download/{id}")).call())?;
        archive(result.into_reader().take(MAX_BYTES), query, progress)
    })
}

fn archive(input: impl Read, query: &str, progress: &Progress) -> io::Result<Alignment> {
    // Limit both compressed and expanded bytes. Never extract paths from a remote archive.
    let mut tar = tar::Archive::new(GzDecoder::new(input).take(MAX_BYTES + 1));
    let mut uniref = None;
    let mut environmental = None;
    for entry in tar.entries()? {
        progress.check()?;
        let mut entry = entry?;
        if !entry.header().entry_type().is_file() {
            continue;
        }
        let slot = match entry.path()?.file_name().and_then(|n| n.to_str()) {
            Some("uniref.a3m") => &mut uniref,
            Some("bfd.mgnify30.metaeuk30.smag30.a3m") => &mut environmental,
            _ => continue,
        };
        if slot.is_some() || entry.size() > MAX_BYTES {
            return Err(io::Error::other("Duplicate or oversized MMseqs2 result"));
        }
        let mut data = Vec::new();
        entry.read_to_end(&mut data)?;
        *slot = Some(data);
    }
    let mut reader = tar.into_inner();
    io::copy(&mut reader, &mut io::sink())?;
    if reader.limit() == 0 {
        return Err(io::Error::other("MMseqs2 result exceeds 64 MiB"));
    }
    let data = uniref.ok_or_else(|| io::Error::other("MMseqs2 result lacks uniref.a3m"))?;
    let mut alignment = Alignment::default();
    alignment.append(&data, query.len(), progress)?;
    alignment.check_query(query)?;
    if let Some(extra) = environmental.filter(|e| !e.is_empty() && e != &[0]) {
        alignment.append(&extra, query.len(), progress)?;
    }
    Ok(alignment)
}

#[test]
fn submission_retries_connection_timeouts_but_never_replays_a_sent_post() {
    let mut attempts = 0;
    let mut delays = Vec::new();
    retry(
        Method::POST,
        |seconds| {
            delays.push(seconds);
            Ok(())
        },
        || {
            attempts += 1;
            if attempts < 3 {
                return body(Err(ureq::Error::Timeout(Timeout::Connect))).map(drop);
            }
            Ok(())
        },
    )
    .unwrap();
    assert_eq!(attempts, 3);
    assert_eq!(delays, [2, 4]);
    let result = retry(
        Method::POST,
        |_| panic!("the server may have created the ticket"),
        || body(Err(ureq::Error::Timeout(Timeout::Global))),
    );
    assert!(result.is_err());
}

#[test]
fn download_timeouts_survive_archive_reads_and_stop_after_three_attempts() {
    struct Stalled;
    impl Read for Stalled {
        fn read(&mut self, _: &mut [u8]) -> io::Result<usize> {
            Err(ureq::Error::Timeout(Timeout::Global).into_io())
        }
    }
    let mut attempts = 0;
    let result = retry(
        Method::GET,
        |_| Ok(()),
        || {
            attempts += 1;
            let gzip_header = &b"\x1f\x8b\x08\0\0\0\0\0\0\0"[..];
            archive(gzip_header.chain(Stalled), "ACDE", &Progress::default())
        },
    );
    assert_eq!(attempts, 3);
    assert_eq!(result.err().unwrap().kind(), io::ErrorKind::TimedOut);
}

#[test]
fn http_errors_and_invalid_archives_are_not_retried() {
    let unexpected = |_| panic!("expected no retry");
    assert!(
        retry(Method::GET, unexpected, || body(Err(
            ureq::Error::StatusCode(503)
        )))
        .is_err()
    );
    assert!(
        retry(Method::GET, unexpected, || archive(
            &b"bad"[..],
            "ACDE",
            &Progress::default()
        ))
        .is_err()
    );
}

#[test]
fn cancellation_during_backoff_prevents_the_next_request() {
    let progress = Progress::default();
    let mut attempts = 0;
    let result = retry(
        Method::GET,
        |_| {
            progress.cancel();
            progress.check()
        },
        || {
            attempts += 1;
            Err::<(), _>(io::ErrorKind::TimedOut.into())
        },
    );
    assert!(result.is_err());
    assert_eq!(attempts, 1);
}

#[test]
fn archive_merges_databases_in_order_and_checks_each_query() {
    let result = |second: &str| {
        let mut tar = tar::Builder::new(flate2::write::GzEncoder::new(
            Vec::new(),
            Default::default(),
        ));
        for (path, data) in [
            ("bfd.mgnify30.metaeuk30.smag30.a3m", second),
            ("uniref.a3m", ">101\nACDE\n>hit\nACY-\n\0"),
            ("irrelevant.a3m", "unrelated"),
        ] {
            let mut header = tar::Header::new_gnu();
            header.set_path(path).unwrap();
            header.set_size(data.len() as u64);
            header.set_cksum();
            tar.append(&header, data.as_bytes()).unwrap();
        }
        let bytes = tar.into_inner().unwrap().finish().unwrap();
        archive(&bytes[..], "ACDE", &Progress::default())
    };
    let a = result(">101\nACDE\n>env\nGgTDE\n\0").unwrap();
    assert_eq!(a.records, 3);
    let mut hits = a.hits(2);
    assert_eq!(hits.next().unwrap()[2].code, 18);
    assert_eq!(hits.next().unwrap()[1].deletion, 1);
    assert!(result(">101\nGGGG").is_err());
    assert!(archive(&b"bad"[..], "ACDE", &Progress::default()).is_err());
}
