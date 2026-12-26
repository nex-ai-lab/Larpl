use std::cell::Cell;
use std::hint::black_box;
use std::sync::Arc;
use std::thread::LocalKey;

use super::*;
use crate::pacing::counting::allocations;

const DECODES: u32 = 20_000;

type Slot<const N: usize> = LocalKey<Cell<Option<Arc<[u32; N]>>>>;
type Owned = (bool, Arc<[u32; 14]>, Arc<[u32; 16]>);

thread_local! {
    static RESOURCE: Cell<Option<Arc<[u32; 14]>>> = const { Cell::new(None) };
    static DESC: Cell<Option<Arc<[u32; 16]>>> = const { Cell::new(None) };
}

fn owned<const N: usize>(slot: &'static Slot<N>, words: [u32; N]) -> Arc<[u32; N]> {
    slot.with(|cell| {
        let held = match cell.take() {
            Some(mut held) => match Arc::get_mut(&mut held) {
                Some(room) => {
                    *room = words;
                    held
                }
                None => Arc::new(words),
            },
            None => Arc::new(words),
        };
        cell.set(Some(Arc::clone(&held)));
        held
    })
}

fn owned_placed_of(i: u32, generation: u32) -> Owned {
    let payload = payload(i, generation);
    let bits = payload & ((1 << PLACED_ADDRESS_BITS) - 1);
    let address = if generation >> KIND_SHIFT == MIP { crate::mips::from_record(bits) } else { bits };
    let &(unordered, resource, rest) = shape_at((payload >> PLACED_ADDRESS_BITS) as usize).unwrap();
    let mut desc = [0u32; 16];
    desc[..10].copy_from_slice(&rest[..10]);
    (desc[10], desc[11]) = (address as u32, (address >> 32) as u32);
    desc[12..].copy_from_slice(&rest[10..]);
    (unordered, owned(&RESOURCE, resource), owned(&DESC, desc))
}

fn placed(unordered: bool, dimension: u32, format: u32, address: u64) -> ([u32; 14], [u32; 16], bool) {
    let buffer = dimension == 1;
    let mut resource = [if buffer { 1 } else { 3 }, 7, 0, 0, 256, 0, 64, 1 | 1 << 16, format, 1, 0, 1, 0, 9];
    if buffer {
        (resource[6], resource[8]) = (1, 0);
    }
    let mut desc = std::array::from_fn(|word| 0x100 * format + word as u32);
    (desc[0], desc[1]) = (format, dimension);
    (desc[10], desc[11]) = (address as u32, (address >> 32) as u32);
    (resource, desc, unordered)
}

fn placed_views() -> Vec<([u32; 14], [u32; 16], bool)> {
    let mut views = Vec::new();
    for unordered in [false, true] {
        for dimension in [1, 4, 5, 8] {
            for format in [10, 28, 42, 54] {
                for address in [0x10_0000, 0x00ff_ffff_f000, crate::mips::HANDLE | 0x100_0012, crate::mips::HANDLE | 1 << 45 | 0x12] {
                    views.push(placed(unordered, dimension, format, address));
                }
            }
        }
    }
    views
}

#[test]
fn placed_records_decode_inline_to_every_word_the_owned_decode_gave_without_allocating() {
    let views = placed_views();
    let mut records = Vec::new();
    for &(resource, desc, unordered) in &views {
        let [i, generation] = words_for(&View::placed(unordered, resource, desc));
        assert!(matches!(generation >> KIND_SHIFT, PLACED | MIP) && !is_ring_named(i, generation));
        let (was_unordered, was_resource, was_desc) = owned_placed_of(i, generation);
        assert_eq!(view_at(i, generation), Some(View::Placed(was_unordered, *was_resource, *was_desc)));
        assert_eq!(was_unordered, unordered);
        assert_eq!(*was_resource, crate::resource::placed_desc_key(&resource));
        let mut named = normalize_placed_desc(unordered, &desc);
        let address = u64::from(desc[10]) | u64::from(desc[11]) << 32;
        if crate::mips::is_handle(address) {
            let handle = crate::mips::from_record(crate::mips::to_record(address));
            (named[10], named[11]) = (handle as u32, (handle >> 32) as u32);
        }
        assert_eq!(*was_desc, named);
        records.push([i, generation]);
    }
    let decode = |kept: &mut Option<View>, step: u32| {
        let [i, generation] = records[step as usize % records.len()];
        *kept = black_box(view_at(i, generation));
        black_box(view_at(i, generation).map(|view| view.is_buffer()));
    };
    let mut kept = None;
    let start = std::time::Instant::now();
    let ((), inline) = allocations(|| (0..DECODES).for_each(|step| decode(&mut kept, step)));
    let inline_time = start.elapsed();
    let mut kept = None;
    let start = std::time::Instant::now();
    let ((), arcs) = allocations(|| {
        for step in 0..DECODES {
            let [i, generation] = records[step as usize % records.len()];
            kept = Some(black_box(owned_placed_of(i, generation)));
            black_box(owned_placed_of(i, generation).1[0]);
        }
    });
    let owned_time = start.elapsed();
    drop(kept);
    println!("BENCH placed decode pairs={DECODES} inline={inline_time:?} allocations={inline} owned={owned_time:?} allocations={arcs}");
    assert_eq!(inline, 0);
    assert!(arcs >= u64::from(DECODES), "the owned decode allocates while another view lives");
}

#[test]
fn ring_named_and_table_views_decode_to_the_words_they_were_made_of_without_allocating() {
    let (resource, desc, _) = placed(true, 1, 42, 0x20_0000);
    let framed = View::placed(true, resource, desc);
    let named = setnames::on().then(|| placed_words(setnames::FRAMED_SHAPE, setnames::name(&framed).expect("a ring slot")));
    let wide = View::Placed(false, resource, std::array::from_fn(|word| if word == 11 { 1 << 9 } else { desc[word] }));
    let described: [u32; 10] = std::array::from_fn(|word| 0x51 + word as u32);
    let tabled = [
        View::shader(0x7770_1000, Some(described)),
        View::shader(0x7770_1000, None),
        View::unordered(0x7770_2000, 0x7770_3000, Some(described)),
        View::Sampler(std::array::from_fn(|word| 3 * word as u32)),
        View::ConsoleSampler(std::array::from_fn(|word| 5 * word as u32)),
        View::Constant(1 << 50, 64),
        wide,
    ];
    let mut expected: Vec<_> = tabled.iter().map(|view| (words_for(view), view.clone())).collect();
    assert!(expected.iter().all(|([_, generation], _)| is_table_generation(*generation)));
    expected.extend(named.map(|words| (words, framed)));
    assert_eq!(view_at(expected[0].0[0], expected[0].0[1]).as_ref(), Some(&expected[0].1));
    let ((), made) = allocations(|| {
        for _ in 0..1000 {
            for ([i, generation], view) in &expected {
                assert_eq!(view_at(*i, *generation).as_ref(), Some(view));
                assert_eq!(peek_at_record(*i, *generation).as_ref(), Some(view));
            }
        }
    });
    assert_eq!(made, 0);
    for ([i, generation], view) in &expected {
        let constant = if let View::Constant(address, size) = view { Some((*address, *size)) } else { None };
        assert_eq!(constant_at_record(*i, *generation), constant);
    }
    let [i, generation] = words_for(&View::Constant(0x1234_5600, 256));
    assert_eq!(constant_at_record(i, generation), Some((0x1234_5600, 256)));
    let ended = expected[0].0;
    forget(0x7770_1000);
    assert_eq!(view_at(ended[0], ended[1]), None);
    assert_eq!(constant_at_record(ended[0], ended[1]), None);
    forget(0x7770_2000);
}

#[test]
fn a_half_width_twin_changes_only_its_format_and_allocates_nothing() {
    for (format, twin) in [(10, 12), (14, 12), (34, 36), (38, 36), (54, 57), (59, 57)] {
        for unordered in [false, true] {
            let (resource, desc, _) = placed(unordered, 1, format, 0x30_0000);
            let view = View::placed(unordered, resource, desc);
            let (made, allocated) = allocations(|| crate::halves::twin(&view));
            let mut shown = desc;
            shown[0] = twin;
            assert_eq!((made, allocated), (Some(View::placed(unordered, resource, shown)), 0));
            assert_eq!(view, View::placed(unordered, resource, desc));
        }
    }
}
