//! User-facing AF3 commands shared by the Patinae console and the panel.
use crate::task::{Entity, Kind, MsaSource, Request, push_entity_field};
use patinae_plugin::prelude::*;
use serde::{Deserialize, Serialize};
use serde_json::Value;
use std::fmt::Write;

pub(super) const PREDICT_TASK: &str = "af3";
pub(super) const STATUS_TASK: &str = "af3.status";
pub(super) const CANCEL_TASK: &str = "af3.cancel";
pub(super) const DEFAULT_OBJECT: &str = "af3_prediction";

// Based in part on colabfold-js by Sergey Ovchinnikov (revision 259d6341).
const THIRD_PARTY_NOTICE: &str = r#"Third-party notice for adapted WGSL kernels and input processing

----------------------------------------------------------------------------
"THE BEER-WARE LICENSE" (Revision 42):

Sergey Ovchinnikov <https://github.com/sokrypton> wrote this. As long as you
retain this notice you can do whatever you want with this stuff. If we meet
some day, and you think this stuff is worth it, you can buy me a beer in
return.
----------------------------------------------------------------------------"#;

pub(super) fn object_name(name: &str) -> Result<&str, &'static str> {
    if name.len() > 64
        || !name.starts_with(|c: char| c.is_ascii_alphabetic())
        || !name.bytes().all(|c| c.is_ascii_alphanumeric() || c == b'_')
    {
        return Err(
            "Object name must start with a letter and use up to 64 letters, digits or underscores",
        );
    }
    Ok(name)
}

pub(super) struct Af3;

enum Action {
    Help,
    License,
    Status,
    Cancel,
    Predict(Predict),
}

impl Action {
    fn parse(line: &str) -> Result<Self, String> {
        let line = line.trim();
        if line.is_empty() {
            return Ok(Self::Help);
        }
        // Keep uppercase protein sequences like CANCEL distinct from control verbs.
        let end = line
            .find(|c: char| c.is_whitespace() || c == ',')
            .unwrap_or(line.len());
        let (verb, rest) = line.split_at(end);
        let action = match verb {
            "status" => Self::Status,
            "cancel" => Self::Cancel,
            "license" | "--license" => Self::License,
            "predict" => return Predict::parse(rest).map(Self::Predict),
            _ => return Predict::legacy(line).map(Self::Predict),
        };
        if !rest.is_empty() {
            return Err(format!("'af3 {verb}' takes no arguments"));
        }
        Ok(action)
    }
}

/// Keep the same task payload for both input syntaxes and the background job.
#[derive(Serialize, Deserialize)]
pub(super) struct Predict {
    pub(super) name: String,
    #[serde(flatten)]
    pub(super) request: Request,
}

// Global prediction settings occur once, independent of the per-chain inputs.
#[derive(Default)]
struct Options<'a> {
    name: Option<&'a str>,
    steps: Option<&'a str>,
    recycles: Option<&'a str>,
    seed: Option<&'a str>,
}

impl Predict {
    pub(super) fn new(name: &str, mut request: Request) -> Result<Self, String> {
        let name = object_name(name)?.to_owned();
        request.validate()?;
        Ok(Self { name, request })
    }

    fn from_fields(entities: Vec<Entity>, options: Options<'_>) -> Result<Self, String> {
        let mut request = Request {
            entities,
            ..Request::default()
        };
        if let Some(value) = options.steps {
            request.steps = value.parse().map_err(|_| "Invalid diffusion step count")?;
        }
        if let Some(value) = options.recycles {
            request.recycles = value.parse().map_err(|_| "Invalid recycle count")?;
        }
        if let Some(value) = options.seed {
            request.seed = value
                .parse()
                .map_err(|_| "Seed must be an unsigned 32-bit integer")?;
        }
        Self::new(options.name.unwrap_or(DEFAULT_OBJECT), request)
    }

    pub(super) fn parse(input: &str) -> Result<Self, String> {
        const EXAMPLE: &str = "Use 'af3 predict protein=ACDE protein=GGGG' for two chains.";
        let mut entities = Vec::new();
        let mut options = Options::default();
        for field in input.split_whitespace() {
            let Some((key, value)) = field.split_once('=') else {
                return Err(format!("Expected key=value. {EXAMPLE}"));
            };
            if key.is_empty() || (value.is_empty() && !key.eq_ignore_ascii_case("protein")) {
                return Err(format!("Empty key or value in '{field}'. {EXAMPLE}"));
            }
            let option = match key {
                "name" => &mut options.name,
                "steps" => &mut options.steps,
                "recycles" => &mut options.recycles,
                "seed" => &mut options.seed,
                _ => {
                    push_entity_field(&mut entities, key, value)
                        .map_err(|why| format!("{why}. See 'help af3' for available fields."))?;
                    continue;
                }
            };
            if option.replace(value).is_some() {
                return Err(format!("Duplicate '{key}' option"));
            }
        }
        if entities.is_empty() {
            return Err(format!("Expected at least one entity. {EXAMPLE}"));
        }
        Self::from_fields(entities, options)
    }

    // Existing PML scripts can still specify chains and positional settings.
    fn legacy(line: &str) -> Result<Self, String> {
        let mut fields = line.split(',').map(str::trim);
        let entities = Entity::parse_list(fields.next().unwrap_or_default())?;
        let options = Options {
            name: fields.next(),
            steps: fields.next(),
            recycles: fields.next(),
            seed: fields.next(),
        };
        if fields.next().is_some() {
            return Err("Too many positional arguments. See 'help af3'.".into());
        }
        Self::from_fields(entities, options)
    }

    /// Keep paths, URLs and SMILES intact across the host command parser.
    pub(super) fn command(&self) -> String {
        fn encoded(out: &mut String, key: &str, value: &str) {
            write!(out, " {key}_hex=").unwrap();
            for byte in value.bytes() {
                write!(out, "{byte:02x}").unwrap();
            }
        }
        let mut out = String::from("af3 predict");
        for entity in &self.request.entities {
            if entity.kind == Kind::Smiles {
                encoded(&mut out, "smiles", &entity.value);
            } else {
                write!(
                    out,
                    " {}={}",
                    entity.kind.label().to_ascii_lowercase(),
                    entity.value
                )
                .unwrap();
            }
            match &entity.msa {
                Some(MsaSource::A3m(path)) => encoded(&mut out, "a3m", path),
                Some(MsaSource::Mmseqs(url)) => encoded(&mut out, "mmseqs", url),
                None => {}
            }
        }
        write!(
            out,
            " name={} steps={} recycles={} seed={}",
            self.name, self.request.steps, self.request.recycles, self.request.seed
        )
        .unwrap();
        out
    }
}

impl Command for Af3 {
    fn name(&self) -> &str {
        "af3"
    }
    fn argument_syntax(&self) -> ArgumentSyntax {
        ArgumentSyntax::Verbatim
    }
    fn runtime_requirements(&self) -> CommandRuntimeRequirements {
        CommandRuntimeRequirements::NONE
    }
    fn execute<'v, 'r>(
        &self,
        ctx: &mut CommandContext<'v, 'r, dyn ViewerLike + 'v>,
        args: &ParsedCommand,
    ) -> CmdResult {
        let action = Action::parse(args.raw_args().unwrap_or_default())
            .map_err(|why| CmdError::invalid_argument("af3", why))?;
        let mut task = match action {
            Action::Help => {
                ctx.print(self.help());
                return Ok(());
            }
            Action::License => {
                ctx.print(THIRD_PARTY_NOTICE);
                return Ok(());
            }
            Action::Status => PluginTaskRequest::new(STATUS_TASK, Value::Null),
            Action::Cancel => PluginTaskRequest::new(CANCEL_TASK, Value::Null),
            Action::Predict(prediction) => {
                let payload = serde_json::to_value(prediction)
                    .map_err(|_| CmdError::invalid_argument("af3", "Invalid request"))?;
                PluginTaskRequest::new(PREDICT_TASK, payload)
            }
        };
        task.scene_scoped = task.kind == PREDICT_TASK;
        ctx.request_task(AsyncCommandRequest::Plugin(task))
    }

    command_help! {
        CMD "af3"
        DESCRIPTION [
            "Predict a structure locally and load it with per-atom pLDDT in B factors.",
            "Repeat protein= for each chain. Separate fields with spaces."
        ]
        USAGE [
            "af3 predict type=value [type=value ...] [name=ID] [steps=N] [recycles=N] [seed=N]",
            "af3 predict protein=SEQ [a3m=PATH | mmseqs=URL] ...",
            "af3 status     Show progress or the last result",
            "af3 cancel     Stop the active prediction",
            "af3 license    Print the third-party notice"
        ]
        REQUIRED [{ "entity", "type=value", "Use protein, dna, rna, smiles, modification or crosslink" }]
        OPTIONAL [
            { "name", "string", "Base object name", "af3_prediction" },
            { "steps", "int", "Diffusion steps (1–200)", "200" },
            { "recycles", "int", "Extra trunk passes (0–10)", "0" },
            { "seed", "int", "Unsigned 32-bit seed", "42" }
        ]
        NOTES("PREDICTION") [
            "Place af3-int5.tar.gz in af3/weights. One sample, no templates.",
            "After each protein, optionally add a3m=PATH or mmseqs=URL for its unpaired MSA.",
            "Start with a3m=PATH to read the first protein from the file. Use the panel for spaces.",
            "Only mmseqs= sends that protein sequence to a ColabFold-compatible server.",
            "Use name, steps, recycles and seed once each. Polymer chains follow input order."
        ]
        EXAMPLES [
            "af3 predict a3m=query.a3m",
            "af3 predict protein=ACDE mmseqs=https://api.colabfold.com",
            "af3 predict protein=ACDE protein=GGGG name=test_protein steps=5",
            "af3 predict protein=NLYIQWLKDGGPSSGRPPPS",
            "af3 predict protein=ACDE dna=ACGT rna=ACGU smiles=CCO",
            "af3 predict protein=AKSK modification=A3:SEP crosslink=DSSO:A2-A4"
        ]
    }
}

#[test]
fn msa_sources_belong_to_one_protein_only() {
    let input = "a3m=first.a3m dna=ACGT protein=ACDE mmseqs=https://server.example/api";
    let predict = Predict::parse(input).unwrap();
    let restored: Predict =
        serde_json::from_value(serde_json::to_value(&predict).unwrap()).unwrap();
    assert_eq!(restored.request.entities, predict.request.entities);
    assert_eq!(
        restored.request.entities[0].msa,
        Some(MsaSource::A3m("first.a3m".into()))
    );
    assert_eq!(restored.request.entities[1].msa, None);
    assert_eq!(
        restored.request.entities[2].msa,
        Some(MsaSource::Mmseqs("https://server.example/api".into()))
    );
    for bad in [
        "protein=ACDE a3m=data.a3m mmseqs=https://example.com",
        "dna=ACGT a3m=data.a3m",
        "protein=ACDE a3m=",
        "protein=ACDE a3m_hex=f",
        "protein=ACDE mmseqs_hex=xy",
        "protein=ACDE a3m_hex=ff",
        "protein=ACDE smiles_hex=+1",
        "protein=ACDE mmseqs=file:///tmp",
        "mmseqs=https://example.com",
        "protein=ACDE mmseqs=https://user:pass@example.com",
    ] {
        assert!(Predict::parse(bad).is_err(), "{bad}");
    }
}

#[test]
fn controls_are_standalone_and_cannot_start_predictions() {
    assert!(matches!(Action::parse("  "), Ok(Action::Help)));
    assert!(matches!(Action::parse(" status "), Ok(Action::Status)));
    assert!(matches!(Action::parse("cancel"), Ok(Action::Cancel)));
    assert!(matches!(Action::parse("license"), Ok(Action::License)));
    assert!(matches!(Action::parse("--license"), Ok(Action::License)));
    for verb in ["status", "cancel", "license", "--license"] {
        for extra in [" protein=ACDE", ", demo"] {
            assert!(Action::parse(&format!("{verb}{extra}")).is_err());
        }
    }
    for sequence in ["CANCEL", "PREDICT", "LICENSE"] {
        for line in [
            sequence.to_string(),
            format!("predict protein={}", sequence.to_lowercase()),
        ] {
            let Action::Predict(prediction) = Action::parse(&line).unwrap() else {
                panic!("unexpected control command for {line}")
            };
            assert_eq!(
                prediction.request.entities,
                [Entity::new(Kind::Protein, sequence)]
            );
        }
    }
}

#[test]
fn repeated_proteins_preserve_order_and_settings_are_independent() {
    let line = "predict seed=0 protein=acde name=demo protein=GGGG steps=5 protein=acde";
    let Action::Predict(prediction) = Action::parse(line).unwrap() else {
        panic!("missing prediction")
    };
    let expected =
        serde_json::to_value(Predict::legacy("ACDE:GGGG:ACDE, demo, 5, 0, 0").unwrap()).unwrap();
    assert_eq!(serde_json::to_value(&prediction).unwrap(), expected);
    let restored: Predict = serde_json::from_value(expected).unwrap();
    assert_eq!(restored.command(), prediction.command());
    for key in ["name=demo", "steps=1", "seed=0", "recycles=2"] {
        let line = format!("predict {key} protein=ACDE {key}");
        assert!(matches!(Action::parse(&line), Err(e) if e.contains("Duplicate")));
    }
}

#[test]
fn typed_inputs_keep_the_same_payload_in_scripts_and_panel_commands() {
    let inputs = "protein=ACDE a3m=first.a3m protein=GGGG dna=ACGT rna=ACGU smiles=CC(=O)O";
    let legacy = Predict::legacy(&format!("{inputs}, model, 12, 1, 7")).unwrap();
    let named = Predict::parse(&format!("{inputs} recycles=1 seed=7 steps=12 name=model")).unwrap();
    assert_eq!(legacy.command(), named.command());
    assert_eq!(named.request.entities[4].value, "CC(=O)O");
    assert_eq!(named.request.recycles, 1);
}

#[test]
fn legacy_sequences_and_defaults() {
    use serde_json::json;
    assert_eq!(
        serde_json::to_value(Predict::legacy(" acD :E ").unwrap()).unwrap(),
        json!({"entities":[{"kind":"protein","value":"ACD"},{"kind":"protein","value":"E"}],"name":"af3_prediction","steps":200,"recycles":0,"seed":42})
    );
    assert_eq!(
        Predict::legacy("ACDE, demo, 12, 2, 0")
            .unwrap()
            .request
            .recycles,
        2
    );
}
#[test]
fn reject_invalid_inputs() {
    for s in [
        "predict",
        "predict steps=3",
        "predict protein=",
        "predict protein=ACDE protein=",
        "predict ACDE GGGG",
        "predict protein=ACDE:GGGG",
        "predict protein=ACDE, protein=GGGG",
        "predict protein=ACDE typo=4",
        "predict protein=ACDE steps=201",
        "predict protein=ACDE recycles=11",
        "predict protein=ACDE seed=-1",
        "predict protein=ACDE name=3bad",
        "ADE",
        "ACDE:",
        "AC: :DE",
        "ACDGX",
        "acdg, abc;quit",
        "acdg, 1",
        "acdg, a, 0",
        "acdg, x, 20, -1",
        "acdg, x, 1, 0, 0, 1",
    ] {
        assert!(Action::parse(s).is_err(), "{s}");
    }
    assert!(Action::parse(&vec!["A"; 63].join(":")).is_err());
}

#[test]
fn command_preserves_sequences_above_the_old_limit() {
    let sequence = "A".repeat(2049);
    assert_eq!(
        Predict::legacy(&sequence).unwrap().request.entities[0].value,
        sequence
    );
}
