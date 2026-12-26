use std::collections::HashMap;

#[derive(Default)]
pub(super) struct ModSlots {
    keys: Vec<String>,
    slots: HashMap<String, u32>,
}

impl ModSlots {
    pub(super) fn claim(&mut self, key: &str) -> u32 {
        if let Some(slot) = self.slots.get(key) {
            return *slot;
        }
        let slot = self.keys.len() as u32;
        self.keys.push(key.to_owned());
        self.slots.insert(key.to_owned(), slot);
        slot
    }

    pub(super) fn slot(&self, key: &str) -> Option<u32> {
        self.slots.get(key).copied()
    }

    pub(super) fn key(&self, slot: u32) -> Option<&str> {
        self.keys.get(slot as usize).map(String::as_str)
    }
}
