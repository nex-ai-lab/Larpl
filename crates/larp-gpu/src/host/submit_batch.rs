/// Append already-admitted DIRECT lists to the last prelude batch inside one
/// submission. Group ends are fence marks, including repeated marks for empty
/// groups, and stay at precisely the same command-list boundaries.
pub(super) fn prepend<T>(preludes: &mut Vec<T>, lists: &mut Vec<T>, ends: &mut [usize]) -> usize {
    let prefix = preludes.len();
    preludes.append(lists);
    for end in ends {
        *end += prefix;
    }
    prefix
}

pub(crate) fn append_run<T>(
    lists: &mut Vec<T>, order: &mut Vec<usize>, incoming: Vec<T>, indices: Vec<usize>,
) {
    let base = lists.len();
    order.extend(indices.into_iter().map(|index| {
        assert!(index < incoming.len());
        base.checked_add(index).expect("command list index")
    }));
    lists.extend(incoming);
}

#[cfg(test)]
mod tests {
    use super::{append_run, prepend};

    #[test]
    fn order_uses_owner_count_even_with_repeats_and_empty_runs() {
        let mut lists = vec!['A', 'B'];
        let mut order = vec![1, 0, 1];
        append_run(&mut lists, &mut order, vec![], vec![]);
        append_run(&mut lists, &mut order, vec!['C', 'D'], vec![1, 1, 0]);
        assert_eq!(order, [1, 0, 1, 3, 3, 2]);
        assert_eq!(order.iter().map(|&i| lists[i]).collect::<String>(), "BABDDC");
    }


    #[test]
    fn independent_preludes_join_the_first_group_without_reordering() {
        let mut preludes = vec!["object", "mip", "texture"];
        let mut lists = vec!["title 0", "title 1", "readback"];
        let mut ends = [];
        assert_eq!(prepend(&mut preludes, &mut lists, &mut ends), 3);
        assert!(lists.is_empty());
        assert_eq!(
            preludes,
            ["object", "mip", "texture", "title 0", "title 1", "readback"]
        );
    }

    #[test]
    fn every_bottom_of_pipe_fence_still_follows_the_same_list() {
        let mut preludes = vec![1, 2];
        let mut lists = vec![3, 4, 5, 6];
        let mut ends = [0, 2, 2, 3];
        prepend(&mut preludes, &mut lists, &mut ends);
        assert_eq!(ends, [2, 4, 4, 5]);
        let mut start = 0;
        let groups = ends
            .into_iter()
            .chain([preludes.len()])
            .map(|end| {
                let batch = &preludes[start..end];
                start = end;
                batch
            })
            .collect::<Vec<_>>();
        assert_eq!(groups, [&[1, 2][..], &[3, 4], &[], &[5], &[6]]);
    }
}
