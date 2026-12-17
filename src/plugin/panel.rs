use super::{
    Status,
    command::{DEFAULT_OBJECT, Predict},
};
use crate::task::{CHAIN_IDS, Entity, Kind, MsaSource, Request};
use patinae_plugin::prelude::*;

impl Kind {
    fn placeholder(self) -> &'static str {
        match self {
            Self::Protein => "Amino acid sequence",
            Self::Dna => "DNA sequence",
            Self::Rna => "RNA sequence",
            Self::Smiles => "SMILES string",
            Self::Modification => "A3 SEP",
            Self::Crosslink => "DSSO: A2 - B1",
        }
    }
}

struct EntityInput {
    // Keep the editor identity stable when an earlier entity is removed.
    id: usize,
    choosing_type: bool,
    entity: Entity,
}

impl EntityInput {
    fn new(id: usize) -> Self {
        Self {
            id,
            choosing_type: false,
            entity: Entity::new(Kind::Protein, ""),
        }
    }

    fn select_msa(&mut self, mode: &str) {
        if self.entity.kind != Kind::Protein {
            return;
        }
        let source = &mut self.entity.msa;
        match (mode, &*source) {
            ("none", _) => *source = None,
            ("file", Some(MsaSource::A3m(_))) | ("server", Some(MsaSource::Mmseqs(_))) => {}
            ("file", _) => *source = Some(MsaSource::A3m(String::new())),
            ("server", _) => *source = Some(MsaSource::Mmseqs("https://api.colabfold.com".into())),
            _ => {}
        }
    }

    fn msa_controls(&self, controls: &mut Vec<PanelControl>) {
        let mode = match self.entity.msa {
            None => "none",
            Some(MsaSource::A3m(_)) => "file",
            Some(MsaSource::Mmseqs(_)) => "server",
        };
        controls.push(PanelControl::Select {
            id: format!("msa-{}", self.id),
            label: "MSA".into(),
            value: mode.into(),
            options: vec![
                PanelOption::new("Query only", "none"),
                PanelOption::new("A3M file", "file"),
                PanelOption::new("MMseqs2", "server"),
            ],
        });
        let (label, value, placeholder, hint) = match &self.entity.msa {
            None => return,
            Some(MsaSource::A3m(path)) => (
                "A3M path",
                path,
                "/path/to/query.a3m",
                "Leave the sequence blank to use the first record.",
            ),
            Some(MsaSource::Mmseqs(url)) => (
                "Server",
                url,
                "https://…",
                "Predict sends this sequence to the server above.",
            ),
        };
        controls.push(PanelControl::TextInput {
            id: format!("{mode}-{}", self.id),
            label: label.into(),
            value: value.clone(),
            placeholder: placeholder.into(),
        });
        controls.push(PanelControl::Text {
            id: format!("hint-{}", self.id),
            text: hint.into(),
        });
    }

    fn picker(&self, letter: Option<char>) -> PanelControl {
        let select = |id: &str, label: &str, kinds: [Kind; 3]| {
            PanelControlNode::new(PanelControl::Select {
                id: format!("{id}-{}", self.id),
                label: label.into(),
                value: self.entity.kind.label().into(),
                options: kinds
                    .into_iter()
                    .map(|kind| PanelOption::new(kind.label(), kind.label()))
                    .collect(),
            })
        };
        PanelControl::Group(
            PanelGroup::new(
                format!("type-{}", self.id),
                letter.map_or_else(
                    || self.entity.kind.label().into(),
                    |id| format!("Entity {id} · {}", self.entity.kind.label()),
                ),
                vec![
                    select("polymer", "Polymer", Kind::POLYMERS),
                    select("other", "Other", Kind::OTHER),
                ],
            )
            .open(self.choosing_type),
        )
    }
}

pub struct Panel {
    status: Status,
    entities: Vec<EntityInput>,
    next_id: usize,
    name: String,
    steps: u32,
    recycles: u32,
    seed: String,
    settings_open: bool,
    error: Option<String>,
}

impl Panel {
    pub fn new(status: Status) -> Self {
        let defaults = Request::default();
        Self {
            status,
            entities: vec![EntityInput::new(0)],
            next_id: 1,
            name: DEFAULT_OBJECT.into(),
            steps: defaults.steps,
            recycles: defaults.recycles,
            seed: defaults.seed.to_string(),
            error: None,
            settings_open: false,
        }
    }

    fn polymer_ids(&self) -> Vec<usize> {
        self.entities
            .iter()
            .filter(|e| e.entity.kind.polymer())
            .map(|e| e.id)
            .collect()
    }

    // Site labels follow the original editor through chain renumbering. A
    // removed target must not silently resolve to the next chain in the list.
    fn remap_sites(&mut self, old: &[usize]) {
        let new = self.polymer_ids();
        if new == old {
            return;
        }
        let site = |s: &str| {
            let Some(first) = s.trim_start().as_bytes().first() else {
                return s.to_owned();
            };
            let Some(id) = CHAIN_IDS
                .iter()
                .position(|c| c == first)
                .and_then(|i| old.get(i))
            else {
                return s.to_owned();
            };
            let letter = new
                .iter()
                .position(|other| other == id)
                .map_or('?', |i| char::from(CHAIN_IDS[i]));
            s.replacen(char::from(*first), &letter.to_string(), 1)
        };
        for input in &mut self.entities {
            let row = &mut input.entity;
            match row.kind {
                Kind::Modification => row.value = site(&row.value),
                Kind::Crosslink => {
                    if let Some((code, targets)) = row.value.split_once(':') {
                        let targets = targets.split('-').map(site).collect::<Vec<_>>().join("-");
                        row.value = format!("{code}:{targets}");
                    }
                }
                _ => {}
            }
        }
    }

    fn entity_controls(&self, controls: &mut Vec<PanelControl>) {
        use PanelControl::*;
        let mut polymer = 0;
        let mut ligand = self
            .entities
            .iter()
            .filter(|e| e.entity.kind.polymer())
            .count();
        for input in &self.entities {
            let entity = &input.entity;
            let letter = if entity.kind.polymer() {
                polymer += 1;
                Some(char::from(CHAIN_IDS[polymer - 1]))
            } else if entity.kind == Kind::Smiles {
                ligand += 1;
                Some(char::from(CHAIN_IDS[ligand - 1]))
            } else {
                None
            };
            controls.push(input.picker(letter));
            let field = TextArea(PanelTextArea::new(
                format!("chain-{}", input.id),
                "",
                &entity.value,
                entity.kind.placeholder(),
                2,
                false,
            ));
            if self.entities.len() == 1 {
                controls.push(field);
            } else {
                let remove = ButtonRow {
                    id: format!("actions-{}", input.id),
                    buttons: vec![PanelButton::new(
                        format!("remove-{}", input.id),
                        letter.map_or_else(
                            || format!("Remove {}", entity.kind.label()),
                            |id| format!("Remove entity {id}"),
                        ),
                        "clear",
                        false,
                    )],
                };
                controls.push(Row(PanelRow::new(
                    format!("row-{}", input.id),
                    vec![
                        PanelControlNode::new(field).grow(1.0),
                        PanelControlNode::new(remove).grow(0.20),
                    ],
                )));
            }
            if entity.kind == Kind::Protein {
                input.msa_controls(controls);
            }
        }
        let mut actions = vec![
            PanelControlNode::new(Text {
                id: "limit".into(),
                text: "4+ tokens · GPU limited".into(),
            })
            .grow(1.0),
        ];
        if self.entities.len() < CHAIN_IDS.len() {
            actions.push(
                PanelControlNode::new(Button {
                    id: "add-chain".into(),
                    label: "+ Add entity".into(),
                    primary: false,
                })
                .grow(2.0),
            );
        }
        controls.push(Row(PanelRow::new("chain-actions", actions)));
    }

    fn command(&self) -> Result<String, String> {
        let seed = self
            .seed
            .trim()
            .parse::<u32>()
            .map_err(|_| "Seed must be an unsigned 32-bit integer")?;
        let request = Request {
            entities: self.entities.iter().map(|e| e.entity.clone()).collect(),
            steps: self.steps,
            recycles: self.recycles,
            seed,
        };
        Ok(Predict::new(self.name.trim(), request)?.command())
    }
}

impl PluginPanel for Panel {
    fn descriptor(&self) -> PanelDescriptor {
        PanelDescriptor::right("af3", "AlphaFold 3")
            .icon("AF")
            .default_visible(false)
    }
    fn runtime_requirements(&self) -> PanelRuntimeRequirements {
        PanelRuntimeRequirements::NONE
    }
    fn snapshot(&mut self, _: &SharedContext<'_>) -> PanelSnapshot {
        use PanelControl::*;
        let (active, message) = self.status.current();
        let mut controls = vec![Heading {
            id: "title".into(),
            text: "AlphaFold 3".into(),
        }];
        if !active {
            self.entity_controls(&mut controls);
            controls.extend([
                TextInput {
                    id: "name".into(),
                    label: "Object".into(),
                    value: self.name.clone(),
                    placeholder: DEFAULT_OBJECT.into(),
                },
                Group(
                    PanelGroup::new(
                        "settings",
                        "Sampling settings",
                        vec![
                            PanelControlNode::new(Number {
                                id: "steps".into(),
                                label: "Diffusion steps".into(),
                                value: self.steps as f32,
                                min: 1.,
                                max: Request::MAX_STEPS as f32,
                                step: 1.,
                            }),
                            PanelControlNode::new(Number {
                                id: "recycles".into(),
                                label: "Recycles".into(),
                                value: self.recycles as f32,
                                min: 0.,
                                max: Request::MAX_RECYCLES as f32,
                                step: 1.,
                            }),
                            PanelControlNode::new(TextInput {
                                id: "seed".into(),
                                label: "Seed".into(),
                                value: self.seed.clone(),
                                placeholder: "42".into(),
                            }),
                        ],
                    )
                    .open(self.settings_open),
                ),
            ]);
        }
        controls.extend([
            Button {
                id: if active { "cancel" } else { "predict" }.into(),
                label: if active { "Cancel" } else { "Predict" }.into(),
                primary: !active,
            },
            Text {
                id: "status".into(),
                text: if active {
                    message
                } else {
                    self.error.clone().unwrap_or(message)
                },
            },
        ]);
        PanelSnapshot::new(controls)
    }
    fn handle_event(
        &mut self,
        event: PanelEvent,
        _: &SharedContext<'_>,
        _: &mut MessageBus,
    ) -> Vec<PanelAction> {
        self.on_control(&event.control_id, event.value)
    }
}

impl Panel {
    fn on_control(&mut self, id: &str, value: PanelValue) -> Vec<PanelAction> {
        self.error = None;
        match (id, value) {
            ("settings", PanelValue::Bool(open)) => self.settings_open = open,
            ("add-chain", _) if self.entities.len() < CHAIN_IDS.len() => {
                self.entities.push(EntityInput::new(self.next_id));
                self.next_id += 1;
            }
            ("name", PanelValue::Text(v)) => self.name = v,
            ("seed", PanelValue::Text(v)) => self.seed = v,
            ("steps", PanelValue::Number(v)) => self.steps = v.round() as u32,
            ("recycles", PanelValue::Number(v)) => self.recycles = v.round() as u32,
            ("predict", _) => match self.command() {
                Ok(command) => {
                    return vec![PanelAction::ExecuteCommand {
                        command,
                        silent: true,
                    }];
                }
                Err(why) => self.error = Some(why),
            },
            ("cancel", _) => {
                return vec![PanelAction::ExecuteCommand {
                    command: "af3 cancel".into(),
                    silent: true,
                }];
            }
            (id, value) => {
                if let Some((action, key)) = id.split_once('-')
                    && let Ok(key) = key.parse::<usize>()
                    && let Some(i) = self.entities.iter().position(|entity| entity.id == key)
                {
                    match (action, value) {
                        ("type", PanelValue::Bool(open)) => self.entities[i].choosing_type = open,
                        ("polymer" | "other", PanelValue::Text(label)) => {
                            let kinds = if action == "polymer" {
                                Kind::POLYMERS
                            } else {
                                Kind::OTHER
                            };
                            if let Some(kind) = kinds.into_iter().find(|k| k.label() == label) {
                                let old = self.polymer_ids();
                                if kind != Kind::Protein {
                                    self.entities[i].entity.msa = None;
                                }
                                self.entities[i].entity.kind = kind;
                                self.remap_sites(&old);
                                self.entities[i].choosing_type = false;
                            }
                        }
                        ("chain", PanelValue::Text(v)) => self.entities[i].entity.value = v,
                        ("msa", PanelValue::Text(mode)) => self.entities[i].select_msa(&mode),
                        ("file" | "server", PanelValue::Text(v)) => {
                            match (action, &mut self.entities[i].entity.msa) {
                                ("file", Some(MsaSource::A3m(path))) => *path = v,
                                ("server", Some(MsaSource::Mmseqs(url))) => *url = v,
                                _ => {}
                            }
                        }
                        ("remove", _) if self.entities.len() > 1 => {
                            let old = self.polymer_ids();
                            self.entities.remove(i);
                            self.remap_sites(&old);
                        }
                        _ => {}
                    }
                }
            }
        }
        Vec::new()
    }
}

#[test]
fn only_validated_panel_values_enter_repl() {
    let mut panel = Panel::new(Status::default());
    panel.on_control("chain-0", PanelValue::Text("a c\ndE".into()));
    assert_eq!(
        panel.command().unwrap(),
        "af3 predict protein=ACDE name=af3_prediction steps=200 recycles=0 seed=42"
    );
    panel.on_control("chain-0", PanelValue::Text("ACDE, other".into()));
    assert!(panel.command().is_err());
    panel.on_control("chain-0", PanelValue::Text("ACDE".into()));
    panel.name = "fold; quit".into();
    assert!(panel.command().is_err());
}

#[test]
fn chains_follow_field_order_and_keep_their_edits_after_removal() {
    let mut panel = Panel::new(Status::default());
    panel.on_control("chain-0", PanelValue::Text("ac".into()));
    panel.on_control("add-chain", PanelValue::None);
    panel.on_control("chain-1", PanelValue::Text("GG".into()));
    panel.on_control("add-chain", PanelValue::None);
    panel.on_control("chain-2", PanelValue::Text("d\nE".into()));
    assert_eq!(
        panel.command().unwrap(),
        "af3 predict protein=AC protein=GG protein=DE name=af3_prediction steps=200 recycles=0 seed=42"
    );

    panel.on_control("remove-1", PanelValue::None);
    panel.on_control("chain-1", PanelValue::Text("late edit".into()));
    let mut fields = Vec::new();
    panel.entity_controls(&mut fields);
    let mut groups = fields
        .iter()
        .filter(|f| matches!(f, PanelControl::Group(_)));
    let Some(PanelControl::Group(picker)) = groups.nth(1) else {
        panic!("missing second type selector")
    };
    assert_eq!(picker.title, "Entity B · Protein");
    let mut rows = fields.iter().filter(|f| matches!(f, PanelControl::Row(_)));
    let Some(PanelControl::Row(row)) = rows.nth(1) else {
        panic!("missing second chain")
    };
    let PanelControl::TextArea(area) = &row.children[0].control else {
        panic!("missing editor")
    };
    assert_eq!((&*area.id, &*area.value), ("chain-2", "d\nE"));
    let actions = panel.on_control("predict", PanelValue::None);
    let [PanelAction::ExecuteCommand { command, .. }] = actions.as_slice() else {
        panic!("expected prediction");
    };
    assert_eq!(
        command,
        "af3 predict protein=AC protein=DE name=af3_prediction steps=200 recycles=0 seed=42"
    );
    panel.on_control("remove-0", PanelValue::None);
    panel.on_control("remove-2", PanelValue::None);
    assert_eq!(panel.entities.len(), 1);
    assert_eq!(panel.entities[0].entity.value, "d\nE");
}

#[test]
fn msa_stays_with_its_protein_and_survives_the_command_parser() {
    let mut panel = Panel::new(Status::default());
    panel.on_control("msa-0", PanelValue::Text("server".into()));
    panel.on_control("chain-0", PanelValue::Text("ACDE".into()));
    panel.on_control("server-0", PanelValue::Text("http://localhost:8888".into()));
    panel.on_control("add-chain", PanelValue::None);
    panel.on_control("msa-1", PanelValue::Text("file".into()));
    assert!(panel.command().is_err());
    let path = "/tmp/тест 1; quit #.a3m";
    panel.on_control("file-1", PanelValue::Text(path.into()));
    panel.on_control("server-1", PanelValue::Text("late edit".into()));
    panel.on_control("msa-1", PanelValue::Text("file".into()));
    let cmd = panel.command().unwrap();
    assert!(!cmd.contains(['#', ';']));
    let request = Predict::parse(cmd.strip_prefix("af3 predict ").unwrap())
        .unwrap()
        .request;
    assert_eq!(
        request.entities[0].msa,
        Some(MsaSource::Mmseqs("http://localhost:8888".into()))
    );
    assert_eq!(request.entities[1].msa, Some(MsaSource::A3m(path.into())));
    panel.on_control("remove-0", PanelValue::None);
    assert_eq!(panel.entities[0].entity.msa, request.entities[1].msa);
    panel.on_control("polymer-1", PanelValue::Text("DNA".into()));
    assert!(panel.entities[0].entity.msa.is_none());
}

#[test]
fn mixed_entities_round_trip_without_exposing_smiles_to_the_repl() {
    let mut panel = Panel::new(Status::default());
    panel.on_control("chain-0", PanelValue::Text("aksK".into()));
    for (i, (group, kind, value)) in [
        ("other", "Modification", "A3 SEP"),
        ("polymer", "DNA", "acgt"),
        ("other", "SMILES", "C#Cc1ccccc1"),
        ("polymer", "RNA", "Acgu"),
        ("other", "Crosslink", "DSSO: A2 - A4"),
    ]
    .into_iter()
    .enumerate()
    {
        let id = i + 1;
        panel.on_control("add-chain", PanelValue::None);
        panel.on_control(&format!("{group}-{id}"), PanelValue::Text(kind.into()));
        panel.on_control(&format!("chain-{id}"), PanelValue::Text(value.into()));
    }
    let actions = panel.on_control("predict", PanelValue::None);
    let [PanelAction::ExecuteCommand { command, .. }] = actions.as_slice() else {
        panic!("missing prediction")
    };
    assert!(!command.contains('#'));
    let prediction = Predict::parse(command.strip_prefix("af3 predict ").unwrap()).unwrap();
    let request = prediction.request;
    assert_eq!(request.entities[3].value, "C#Cc1ccccc1");
    assert_eq!(request.entities[2], Entity::new(Kind::Dna, "ACGT"));
    assert_eq!(request.entities[4], Entity::new(Kind::Rna, "ACGU"));
    assert_eq!(request.entities[1].value, "A3:SEP");
    assert_eq!(request.entities[5].value, "DSSO:A2-A4");
    let mut controls = vec![];
    panel.entity_controls(&mut controls);
    let titles: Vec<_> = controls
        .iter()
        .filter_map(|row| match row {
            PanelControl::Group(g) => Some(g.title.as_str()),
            _ => None,
        })
        .collect();
    assert_eq!(
        titles,
        [
            "Entity A · Protein",
            "Modification",
            "Entity B · DNA",
            "Entity D · SMILES",
            "Entity C · RNA",
            "Crosslink"
        ]
    );
}

#[test]
fn one_sequence_per_field_and_shared_limits() {
    let mut panel = Panel::new(Status::default());
    panel.on_control("chain-0", PanelValue::Text("ACDE".into()));
    panel.on_control("add-chain", PanelValue::None);
    for bad in [" ", "AC:DE", "AX"] {
        panel.on_control("chain-1", PanelValue::Text(bad.into()));
        assert!(panel.on_control("predict", PanelValue::None).is_empty());
        assert!(
            panel
                .error
                .as_ref()
                .unwrap()
                .to_lowercase()
                .contains("chain b")
        );
    }
    panel.on_control("chain-1", PanelValue::Text("G".repeat(1021)));
    assert!(panel.command().unwrap().starts_with(&format!(
        "af3 predict protein=ACDE protein={} ",
        "G".repeat(1021)
    )));
    for _ in 0..CHAIN_IDS.len() {
        panel.on_control("add-chain", PanelValue::None);
    }
    assert_eq!(panel.entities.len(), CHAIN_IDS.len());
    let mut controls = Vec::new();
    panel.entity_controls(&mut controls);
    let Some(PanelControl::Row(actions)) = controls.last() else {
        panic!("missing chain actions")
    };
    assert_eq!(actions.children.len(), 1);
}

#[test]
fn annotations_follow_polymer_editors_and_block_dangling_sites() {
    let mut panel = Panel::new(Status::default());
    panel.on_control("chain-0", PanelValue::Text("AAAA".into()));
    for (i, (kind, text)) in [
        ("Protein", "KKSS"),
        ("Protein", "KKSS"),
        ("Modification", "B3 SEP"),
        ("Crosslink", "DSSO: B2 - C2"),
    ]
    .into_iter()
    .enumerate()
    {
        let id = i + 1;
        panel.on_control("add-chain", PanelValue::None);
        if kind != "Protein" {
            panel.on_control(&format!("other-{id}"), PanelValue::Text(kind.into()));
        }
        panel.on_control(&format!("chain-{id}"), PanelValue::Text(text.into()));
    }
    panel.on_control("other-0", PanelValue::Text("SMILES".into()));
    assert_eq!(panel.entities[3].entity.value, "A3 SEP");
    assert_eq!(panel.entities[4].entity.value, "DSSO: A2 - B2");
    panel.on_control("polymer-0", PanelValue::Text("Protein".into()));
    assert_eq!(panel.entities[4].entity.value, "DSSO: B2 - C2");
    panel.on_control("remove-1", PanelValue::None);
    assert_eq!(panel.entities[2].entity.value, "?3 SEP");
    assert_eq!(panel.entities[3].entity.value, "DSSO: ?2 - B2");
    assert!(panel.command().unwrap_err().contains("removed"));
}
