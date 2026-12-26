use crate::*;
#[derive(Clone, serde::Serialize, serde::Deserialize)]
pub struct Receipt {
    pub v: u32,
    pub root_id: String,
    pub identity: Identity,
    pub namespace: String,
    pub device_policy: String,
    pub fresh: bool,
}
#[derive(Debug, PartialEq, serde::Serialize)]
#[serde(rename_all = "lowercase")]
pub enum Verdict {
    Same,
    Partial,
    New,
    Unknown,
}
/// Inputs come from signed metadata and an engine receipt only. Independent
/// segment IDs are authoritative only inside a compatible outer namespace.
pub fn verdict(incoming: &Receipt, previous: Option<&Receipt>) -> Verdict {
    let Some(old) = previous else {
        return Verdict::Unknown;
    };
    if [incoming, old].iter().any(|r| {
        !r.fresh
            || r.v != 1
            || r.root_id.is_empty()
            || r.namespace.is_empty()
            || r.device_policy.is_empty()
            || r.identity.validate().is_err()
    }) {
        return Verdict::Unknown;
    }
    let (a, b) = (&incoming.identity, &old.identity);
    if incoming.root_id != old.root_id
        || incoming.namespace != old.namespace
        || incoming.device_policy != old.device_policy
        || a.abi != b.abi
    {
        return Verdict::New;
    }
    if a == b {
        return Verdict::Same;
    }
    let common = a
        .segments
        .iter()
        .filter(|(k, v)| b.segments.get(*k) == Some(*v))
        .count();
    if common > 0 && common < a.segments.len() {
        Verdict::Partial
    } else {
        Verdict::New
    }
}
#[test]
fn receipt_only() {
    let s = "a".repeat(64);
    let a = Receipt {
        v: 1,
        root_id: "r".into(),
        namespace: "n".into(),
        device_policy: "p".into(),
        fresh: true,
        identity: Identity {
            shader_hash: s.clone(),
            pack: s.clone(),
            tune: s.clone(),
            abi: "v1".into(),
            segments: Map::from([("a".into(), s.clone()), ("b".into(), s)]),
        },
    };
    let mut b = a.clone();
    assert_eq!(verdict(&a, None), Verdict::Unknown);
    assert_eq!(verdict(&a, Some(&b)), Verdict::Same);
    b.identity.segments.remove("a");
    assert_eq!(verdict(&a, Some(&b)), Verdict::Partial);
    b.namespace.push('x');
    assert_eq!(verdict(&a, Some(&b)), Verdict::New);
    b.fresh = false;
    assert_eq!(verdict(&a, Some(&b)), Verdict::Unknown)
}
