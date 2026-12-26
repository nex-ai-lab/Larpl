use std::sync::OnceLock;

use super::*;
use crate::pipeline::pc_root::PcPassPipelineMeta;
use larp_shader_abi::pc::{PcPipelineFamily, PcRootOrdinal};

fn dispatch_signatures() -> Option<&'static MeshSignatureCache> {
    static MADE: OnceLock<Option<MeshSignatureCache>> = OnceLock::new();
    MADE.get_or_init(|| {
        MeshSignatureCache::new(&crate::host::host()?.device)
            .inspect_err(|error| tracing::warn!(%error, "pc mesh dispatch signatures: refused"))
            .ok()
    })
    .as_ref()
}

fn is_batchable(meta: &PcPassPipelineMeta) -> bool {
    meta.family == PcPipelineFamily::Mesh
        && !meta.needs_structures()
        && !meta.needs_memory()
        && !meta.access_summary.writes_uav
        && !meta.uses_rect_draw_cbv
}

use crate::draw::mesh_contract::{MeshBindlessItem, NO_ROOT};
use crate::draw::pc_pass::MeshRunStats;

#[derive(Default)]
struct Progress {
    joined: u64,
    runs: u64,
    has_drawn: bool,
}

fn command(item: &MeshBindlessItem, pipeline_key: u64, limit: u32) -> MeshBatchItem {
    let mut cmd = MeshBatchItem {
        pipeline_key, sequence: item.sequence, flags: item.flags,
        arg_offset_or_groups_x: item.arg_offset_or_groups_x,
        groups_y_or_stride: item.groups_y_or_stride, groups_z_or_ring: item.groups_z_or_ring,
        arg_buffer_gpu_va: 0, draw_view_gpu_va: 0, table_compat_key: 0,
    };
    if item.flags & 3 == 0 {
        let groups = [item.arg_offset_or_groups_x, item.groups_y_or_stride.into(), item.groups_z_or_ring.into()];
        if !groups.contains(&0) {
            let [x, y, z] = mesh_grid(groups, limit);
            cmd.arg_offset_or_groups_x = x;
            cmd.groups_y_or_stride = y as u16;
            cmd.groups_z_or_ring = z as u16;
        }
    }
    cmd
}

#[cold]
fn report_refusal(why: Refusal, draws: usize) {
    static REPORTED: [std::sync::Once; REFUSALS.len()] = [const { std::sync::Once::new() }; REFUSALS.len()];
    REPORTED[why as usize].call_once(|| tracing::error!(?why, draws, "a mesh batch was refused, its draws are lost"));
}

fn record_batch(count: usize, outcome: &Result<MeshEmission, Refusal>, stats: &MeshRunStats, progress: &Progress) {
    if let &Err(why) = outcome {
        report_refusal(why, count);
    }
    let add = |shard: Option<&BatchCounters>| {
        let shared = shard.is_none();
        let counters = shard.unwrap_or(&OVERFLOW);
        counters.record(shared, count as u64, outcome);
        if outcome.is_ok() && stats.without_b3 != 0 {
            counters.add(shared, RUNS, progress.runs);
            counters.add(shared, RUNS + 1, stats.without_b3);
        }
        for (i, value) in [stats.legacy, stats.b2, stats.inline_t0, stats.inline, stats.layer, progress.joined,
            stats.fixed_records, stats.record_bytes].into_iter().chain(stats.banks).enumerate()
        {
            if value != 0 {
                counters.add(shared, SPLIT + i, value);
            }
        }
    };
    if BATCH_SHARD.try_with(|&shard| add(shard)).is_err() {
        add(None);
    }
}

impl State {
    pub fn draw_bindless_batch(&mut self, list: &HostList, batch: &MeshBindlessBatch<'_>) -> bool {
        let pipeline = self.pipeline as This;
        if batch.items.is_empty() {
            return true;
        }
        if crate::pipeline::is_skipped(pipeline) {
            #[cfg(feature = "diagnostics")]
            crate::pipeline::note_drop(pipeline);
            return true;
        }
        let Some(p) = crate::pipeline::host_pipeline(pipeline) else {
            #[cfg(feature = "diagnostics")]
            crate::pipeline::note_drop(pipeline);
            record_batch(batch.items.len(), &Err(Refusal::Dropped), &MeshRunStats::default(), &Progress::default());
            return true;
        };
        if p.pc_meta().is_none() {
            record_batch(batch.items.len(), &Err(Refusal::NoPcMeta), &MeshRunStats::default(), &Progress::default());
            return false;
        }
        if self.masked_out() {
            return true;
        }
        self.drawn_over_interface(list);
        let mut stats = MeshRunStats::default();
        let mut items = std::mem::take(&mut self.scratch.mesh_items);
        let mut progress = Progress::default();
        let result = self.emit_bindless(list, batch, p, &mut items, &mut stats, &mut progress);
        self.scratch.mesh_deferred = false;
        self.scratch.mesh_items = items;
        record_batch(batch.items.len(), &result, &stats, &progress);
        progress.has_drawn || result.is_ok()
    }

    fn emit_bindless(
        &mut self, list: &HostList, batch: &MeshBindlessBatch<'_>, p: &HostPipeline,
        items: &mut Vec<MeshBatchItem>, stats: &mut MeshRunStats, progress: &mut Progress,
    ) -> Result<MeshEmission, Refusal> {
        let signatures = dispatch_signatures().ok_or(Refusal::Signatures)?;
        let limit = crate::host::host().map_or(65_535, |host| host.caps.max_mesh_1d);
        items.clear();
        items.extend(batch.items.iter().map(|item| command(item, self.pipeline as u64, limit)));
        let arguments = if batch.items[0].flags & 3 == 0 {
            None
        } else {
            Some(self.mesh_argument_range(list, batch.arg_resource as This, items)?)
        };
        let ring = if let Some((shadow, start, low, len)) = &arguments {
            if unlikely(crate::flicker::enabled()) {
                record_mesh_reads(list, self.pipeline as This, items, shadow, *start, *low);
            }
            let ring = MeshArgumentBuffer::new(&shadow.buffer, shadow.offset(*start), *len)
                .map_err(|_| Refusal::ArgumentRing)?;
            for item in &mut *items {
                item.arg_buffer_gpu_va = ring.gpu_va();
                item.arg_offset_or_groups_x -= low;
                item.groups_z_or_ring = 0;
            }
            Some(ring)
        } else {
            None
        };
        let ring = [ring];
        let rings = MeshArgumentRings { slots32: &ring, slots16: &ring };
        if !items.iter().all(|item| MeshSignatureCache::takes(item, rings)) {
            return Err(Refusal::ArgumentSlot);
        }
        let roots = batch.roots;
        for (&slot, &table) in roots.table_roots.iter().zip(&roots.persistent) {
            if slot != NO_ROOT && table != 0 {
                self.set_table_noted(false, u32::from(slot), table, None);
            }
        }
        if roots.srv_root != NO_ROOT {
            for i in 1..usize::from(roots.srv_count) {
                let slot = u32::from(roots.srv_root) + i as u32;
                let address = roots.srvs[i];
                self.set_view(false, slot, address, crate::list::root_view_size(false, false, slot, address));
            }
        }
        if roots.constant_root != NO_ROOT && roots.constant_count != 0 {
            self.set_constants(false, u32::from(roots.constant_root), &roots.constants[..usize::from(roots.constant_count)], 0);
        }
        self.scratch.mesh_deferred = true;
        let p = self.prepare_bound_pipeline(list, p, false).ok_or(Refusal::Bind)?;
        let meta = p.pc_meta().ok_or(Refusal::Pipeline)?;
        if meta.plan.static_table.is_some() {
            return Err(Refusal::StaticTable);
        }
        let mut total = MeshEmission::default();
        let note = crate::perf_flags::mesh_diag().then(|| {
            let index = SHARD_INDEX.try_with(|&index| index).unwrap_or(SHARD_COUNT);
            move |at| DETAIL_SHARDS[index].add(index == SHARD_COUNT, at, 1)
        });
        self.pack_mesh_runs(list, p, batch, is_batchable(meta), stats, note, |state, range, records| {
            let run = &items[range];
            crate::barriers::flush(list);
            list.mark_work();
            #[cfg(feature = "diagnostics")]
            list.note_op(|| state.op_text(format!("mesh batch {}", run.len()), false));
            #[cfg(not(feature = "diagnostics"))]
            list.note_program(|| state.program_text("mesh batch"));
            let is_halved = state.set_half_ui(|rects, views| {
                scissors(list, rects);
                viewports(list, views);
            });
            let emitted = run.iter().enumerate().try_for_each(|(nth, item)| unsafe {
                state.sent.emit_set(list, false, PcRootOrdinal::PassIdBlockCbv.as_u32(), Arg::Cbv, records.at(nth));
                signatures.dispatch_one(list.list7(), item, rings)?;
                progress.has_drawn = true;
                Ok::<_, anyhow::Error>(())
            });
            if is_halved {
                scissors(list, &state.scissors);
                viewports(list, &state.viewports);
            }
            emitted.map_err(|error| {
                once!(%error, "mesh record dispatch refused");
                PackError::Dispatch
            })?;
            if crate::mini_pix::active() {
                state.mini_pix_record_draw(list, "mb", Some(p), "ready", [run.len() as u32, 1, 1], false, None);
            }
            progress.runs += 1;
            progress.joined += u64::from(run.len() > 1);
            let emissions = if rings.slots32[0].is_some() { &mut total.dispatch_only } else { &mut total.sequential };
            *emissions += run.len() as u32;
            state.local_drawn += run.len() as u64;
            state.queried(list, true);
            Ok(())
        })?;
        Ok(total)
    }
}

#[cfg(test)]
#[test]
fn mesh_record_commands_leave_title_data_in_the_record() {
    let mut item = MeshBindlessItem {
        flags: 0, sequence: 5, arg_offset_or_groups_x: 90_000, groups_y_or_stride: 1,
        groups_z_or_ring: 1, draw_view_va: 256, constants: [7, 8, 9, 10],
        tables: [0, 4, 8, 12], table_rows: [4; 4],
    };
    let direct = command(&item, 123, 65_535);
    assert_eq!(direct.arg_offset_or_groups_x, 65_535);
    item.constants.fill(0);
    item.draw_view_va = 0;
    item.tables.fill(0);
    assert_eq!(command(&item, 123, 65_535), direct);
    item.flags = 1;
    item.groups_y_or_stride = 32;
    let culled = command(&item, 123, 65_535);
    assert_eq!((culled.arg_offset_or_groups_x, culled.groups_y_or_stride), (90_000, 32));
}
