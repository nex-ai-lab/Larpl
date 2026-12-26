use anyhow::{Context, Result, anyhow, bail, ensure};
pub use semver;
pub use serde_json::Value;
use sha2::{Digest, Sha256};
pub type Map<T> = std::collections::BTreeMap<String, T>;
pub mod schema;
pub use schema::*;
pub fn digest(data: &[u8]) -> String {
    format!("{:x}", Sha256::digest(data))
}
pub fn canonical<T: serde::Serialize>(t: &T) -> Result<Vec<u8>> {
    let mut b = serde_json::to_vec(&serde_json::to_value(t)?)?;
    b.push(b'\n');
    Ok(b)
}
// Validate the raw stream before serde can collapse duplicate object keys.
struct Strict(u8);
impl<'de> serde::de::DeserializeSeed<'de> for Strict {
    type Value = ();
    fn deserialize<D: serde::Deserializer<'de>>(self, d: D) -> std::result::Result<(), D::Error> {
        d.deserialize_any(self)
    }
}
impl<'de> serde::de::Visitor<'de> for Strict {
    type Value = ();
    fn expecting(&self, f: &mut std::fmt::Formatter) -> std::fmt::Result {
        write!(f, "bounded JSON")
    }
    fn visit_map<A: serde::de::MapAccess<'de>>(
        self,
        mut a: A,
    ) -> std::result::Result<(), A::Error> {
        use serde::de::Error;
        if self.0 >= 32 {
            return Err(A::Error::custom("depth"));
        }
        let mut keys = std::collections::BTreeSet::new();
        while let Some(k) = a.next_key::<String>()? {
            if !keys.insert(k) {
                return Err(A::Error::custom("duplicate key"));
            }
            a.next_value_seed(Strict(self.0 + 1))?
        }
        Ok(())
    }
    fn visit_seq<A: serde::de::SeqAccess<'de>>(
        self,
        mut a: A,
    ) -> std::result::Result<(), A::Error> {
        if self.0 >= 32 {
            return Err(serde::de::Error::custom("depth"));
        }
        while a.next_element_seed(Strict(self.0 + 1))?.is_some() {}
        Ok(())
    }
    fn visit_unit<E>(self) -> std::result::Result<(), E> {
        Ok(())
    }
    fn visit_str<E>(self, _: &str) -> std::result::Result<(), E> {
        Ok(())
    }
    fn visit_bool<E>(self, _: bool) -> std::result::Result<(), E> {
        Ok(())
    }
    fn visit_i64<E>(self, _: i64) -> std::result::Result<(), E> {
        Ok(())
    }
    fn visit_u64<E>(self, _: u64) -> std::result::Result<(), E> {
        Ok(())
    }
    fn visit_f64<E>(self, _: f64) -> std::result::Result<(), E> {
        Ok(())
    }
}
pub fn parse<T: serde::de::DeserializeOwned>(b: &[u8]) -> Result<T> {
    use serde::de::DeserializeSeed;
    ensure!(b.len() <= 4 << 20);
    Strict(0).deserialize(&mut serde_json::Deserializer::from_slice(b))?;
    Ok(serde_json::from_slice(b)?)
}
pub mod conflicts;
pub mod legacy;
pub mod lmb_config;
pub mod pacing;
pub mod preset_io;
pub mod resolve;
pub mod restart;
pub mod store;
pub mod verdict;
