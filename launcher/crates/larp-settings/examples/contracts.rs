use larp_settings::*;
use schemars::schema_for;
fn main() {
    for (name, s) in [
        ("launcher-manifest", schema_for!(Manifest)),
        ("settings-schema", schema_for!(Catalog)),
        ("conflicts", schema_for!(Conflicts)),
        ("preset", schema_for!(Preset)),
    ] {
        std::fs::write(
            format!("contracts/v1/{name}.schema.json"),
            canonical(&s).unwrap(),
        )
        .unwrap()
    }
}
