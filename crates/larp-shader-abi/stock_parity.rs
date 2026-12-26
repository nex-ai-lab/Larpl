pub struct StockParity {
    pub inputs: &'static str,
    pub translator: &'static str,
    pub scoped: &'static [(&'static str, &'static str)],
}

pub const PROVEN: StockParity = StockParity {
    inputs: "164847aa89a869fe657f19b919af5c4b3ac379509bcda273f768154e50c83027",
    translator: "701645248d7c7f2103051a4b2953fb74aa30e000139318e41673d3bba95ad723",
    scoped: &[
        ("emit/rayquery.rs", "19f5a66685b362032d5ab551f2354a14f0e8c176d54581d4a2a00040ee9c4dba"),
        ("emit/sun_alpha.rs", "becb92d4976794c09bacbf747c187f1125f41ea60f64ed7cbe8ec6d356c25c38"),
    ],
};

pub type Scoped<'a> = Vec<(&'a str, [u8; 32])>;

pub fn inputs_digest(translator: &[u8; 32], data: &[u8; 32], scoped: &[(&str, [u8; 32])]) -> String {
    let mut hash = blake3::Hasher::new();
    hash.update(b"larp-stock-parity-inputs-v1");
    hash.update(translator);
    hash.update(data);
    for (name, digest) in scoped {
        hash.update(&(name.len() as u64).to_le_bytes());
        hash.update(name.as_bytes());
        hash.update(digest);
    }
    hash.finalize().to_hex().to_string()
}

pub fn stock_digests<'a>(
    proven: &StockParity,
    translator: [u8; 32],
    data: &[u8; 32],
    scoped: Scoped<'a>,
) -> ([u8; 32], Scoped<'a>) {
    if inputs_digest(&translator, data, &scoped) != proven.inputs {
        return (translator, scoped);
    }
    let stock = |hex: &str| *blake3::Hash::from_hex(hex).expect("a proven digest is 64 hex digits").as_bytes();
    let scoped = scoped
        .into_iter()
        .map(|(name, digest)| {
            let kept = proven.scoped.iter().find(|(n, _)| *n == name);
            (name, kept.map_or(digest, |(_, hex)| stock(hex)))
        })
        .collect();
    (stock(proven.translator), scoped)
}
