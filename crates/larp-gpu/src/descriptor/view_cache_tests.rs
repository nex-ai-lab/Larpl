use std::sync::mpsc::channel;

use super::*;

const TRIES: u32 = 1000;

fn served_from_the_cache([i, generation]: [u32; 2], view: &View) -> bool {
    take_view_cache_counts();
    (0..TRIES).any(|_| {
        assert_eq!(view_at(i, generation).as_ref(), Some(view));
        take_view_cache_counts()[0] != 0
    })
}

fn free(words: [u32; 2]) {
    VIEWS.write().unwrap_or_else(|e| e.into_inner()).free_ownerless(words[0], words[1]);
}

#[test]
fn a_cached_view_ends_with_its_resource_on_every_thread() {
    const RESOURCE: usize = 0x7771_1000;
    let view = View::shader(RESOURCE, Some([0x61; 10]));
    let words = words_for(&view);
    let (cached, when_cached) = channel();
    let (forgot, when_forgot) = channel();
    let other = {
        let view = view.clone();
        std::thread::spawn(move || {
            cached.send(served_from_the_cache(words, &view)).unwrap();
            when_forgot.recv().unwrap();
            view_at(words[0], words[1])
        })
    };
    assert!(served_from_the_cache(words, &view) && when_cached.recv().unwrap());
    forget(RESOURCE);
    forgot.send(()).unwrap();
    assert_eq!(view_at(words[0], words[1]), None);
    assert_eq!(other.join().unwrap(), None);
}

#[test]
fn a_cached_view_ends_when_its_ownerless_entry_is_given_up_and_reused() {
    let views = [0u64, 1].map(|at| View::Constant((1 << 50) + 0x7772_0000 + 0x100 * at, 64));
    let words = words_for(&views[0]);
    assert!(is_table_generation(words[1]));
    assert!(served_from_the_cache(words, &views[0]));
    free(words);
    assert_eq!(view_at(words[0], words[1]), None);
    let next = words_for(&views[1]);
    assert_ne!(next, words);
    assert_eq!(view_at(words[0], words[1]), None);
    assert!(served_from_the_cache(next, &views[1]));
    free(next);
}

#[test]
fn views_that_share_a_cache_place_never_answer_for_each_other() {
    let made: Vec<_> = (0..4 * VIEW_PLACES as u64)
        .map(|at| View::Constant((1 << 50) + 0x7780_0000 + 0x100 * at, 64))
        .map(|view| (words_for(&view), view))
        .collect();
    for _ in 0..2 {
        for ([i, generation], view) in &made {
            assert_eq!(view_at(*i, *generation).as_ref(), Some(view));
            assert_eq!(view_at(*i, generation ^ 1), None);
            assert_eq!(view_at(*i, *generation).as_ref(), Some(view));
        }
    }
    made.iter().for_each(|(words, _)| free(*words));
    assert!(made.iter().all(|([i, generation], _)| view_at(*i, *generation).is_none()));
}
