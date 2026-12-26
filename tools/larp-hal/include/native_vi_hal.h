#ifndef NATIVE_VI_HAL_H
#define NATIVE_VI_HAL_H

#include <stdint.h>
#include <stddef.h>

#ifdef __cplusplus
extern "C" {
#endif

#define NVI_HAL_ABI_VERSION 1u
/* Optional extension, present only in DLLs built with NVI_EXTRA_PLAN.
   Bind in plan order before direct init returns. Entries use their original
   Win64 signatures and must outlive all callers. Zero means no continuation. */
#define NVI_EXTRA_ABI_VERSION 2u
typedef struct NviExtraBindingV2 {
    uint32_t title_rva, continuation_rva;
    const void *entry;
} NviExtraBindingV2;
typedef struct NviExtraRegistrationV2 {
    uint32_t abi_version, struct_size;
    size_t count;
    const NviExtraBindingV2 *slots;
} NviExtraRegistrationV2;
uint32_t __stdcall nvi_hal_extra_abi_version(void);
int32_t __stdcall nvi_hal_register_extra_detours(const NviExtraRegistrationV2 *);
uint32_t __stdcall nvi_hal_extra_continuation_rva(uint32_t title_rva);
/* Only on Cut 10c plans. Supply the mapped .nvbc and 35 ordered u64 values. */
int32_t __stdcall nvi_hal_configure_boot_v1(uint8_t *section, size_t size, const uint64_t *values, size_t count);

#define NVI_HAL_SLOT_COUNT  82u
#define NVI_S_OK            ((int32_t)0)
#define NVI_E_NOTIMPL       ((int32_t)0x80004001u)
#define NVI_E_INVALIDARG    ((int32_t)0x80070057u)
#define NVI_XSYSTEM_DEVICE_TYPE_SCARLETT_ANACONDA 5u

typedef struct NviXSystemVersion {
    uint16_t major;
    uint16_t minor;
    uint16_t build;
    uint16_t revision;
} NviXSystemVersion;

typedef struct NviXSystemAnalyticsInfo {
    NviXSystemVersion os;
    NviXSystemVersion hosting_os;
    char family[64];
    char form[64];
} NviXSystemAnalyticsInfo;

typedef struct NviXMemWorkingSetStatistics {
    size_t   title_limit;
    size_t   title_used;
    size_t   tools_limit;
    size_t   tools_used;
    uint32_t stack_used;
    uint32_t physical_pages;
    size_t   gpu_optimal_limit;
    size_t   gpu_optimal_used;
    size_t   tools_gpu_optimal_limit;
    size_t   tools_gpu_optimal_used;
    uint32_t kernel_pool_used;
    uint32_t kernel_pool_limit;
} NviXMemWorkingSetStatistics;

typedef void (__stdcall *NviStubLogCallback)(const char *name, uint64_t hit_count);

typedef struct NviHalVtable {
    uint32_t abi_version;
    uint32_t struct_size;

    /* XboxBvhBuilder (7) */
    void *  (__stdcall *bvh_ctor)(void *this_ptr, void *device, uint8_t flag);
    void    (__stdcall *bvh_dtor)(void *this_ptr);
    void    (__stdcall *bvh_build_batched_2x)(void *this_ptr, void *list, uint32_t count, const void *descs);
    void    (__stdcall *bvh_copy)(void *this_ptr, void *list, uint64_t dest, uint64_t source, uint32_t mode);
    void    (__stdcall *bvh_prebuild_info)(void *this_ptr, const void *inputs, const void *stream, void *info);
    int32_t (__stdcall *bvh_rehydrate_batched_2x)(void *this_ptr, void *list, uint32_t count, const void *descs, const uint64_t *cpu);
    void    (__stdcall *bvh_set_64bit_morton_codes)(void *this_ptr, uint8_t enable);

    /* AcpHal / Apu (9) */
    int32_t (__stdcall *acp_hal_allocate_shape_contexts)(void *contexts);
    int32_t (__stdcall *acp_hal_create)(void **out);
    int32_t (__stdcall *acp_hal_release_shape_contexts)(void);
    int32_t (__stdcall *apu_alloc)(void **out, uint32_t *apu, uint32_t size, uint32_t align, uint32_t flags);
    int32_t (__stdcall *apu_create_heap)(uint32_t cached, uint32_t non_cached);
    void    (__stdcall *apu_free)(void *ptr);
    uint8_t (__stdcall *apu_is_virtual_address_valid)(const void *ptr, uint32_t align);
    void *  (__stdcall *apu_map_apu_address)(uint32_t apu);
    uint32_t(__stdcall *apu_map_virtual_address)(const void *ptr);

    /* d3d12_xs (3) */
    int32_t (__stdcall *d3d12_configure_virtual_memory_x)(void *config);
    int32_t (__stdcall *d3d12_serialize_versioned_root_signature)(const void *desc, void **blob, void **error);
    int32_t (__stdcall *d3d12_xbox_create_device)(const void *adapter, const void *params, const void *iid, void **out);

    /* XCRDAPI (1) */
    int32_t (__stdcall *dstorage_get_factory)(const void *iid, void **out);

    /* GameInput (1, ordinal @1) */
    int32_t (__stdcall *game_input_create)(void **out);

    /* xapu (5) */
    int32_t (__stdcall *xapu_connect)(const void *input, void *output, void **handle);
    int32_t (__stdcall *xapu_dequeue_result)(void *handle, void *out);
    int32_t (__stdcall *xapu_disconnect)(void *handle);
    int32_t (__stdcall *xapu_enqueue_command)(void *handle, const void *cmd, uint32_t *total);
    uint32_t(__stdcall *xapu_get_result_count)(void *handle, uint32_t *total);

    /* chad / XDsp (5) */
    int32_t (__stdcall *xdsp_activate)(void *dsp, const void *desc, const void **status, void **stream);
    int32_t (__stdcall *xdsp_connect_with_max_stream_limit)(void *base, uint32_t base_len, uint32_t ir_sec, uint32_t max_streams, uint32_t max_channels, void **out);
    int32_t (__stdcall *xdsp_deactivate)(void *stream);
    int32_t (__stdcall *xdsp_disconnect)(void *dsp);
    int32_t (__stdcall *xdsp_submit_command)(void *stream, const void *cmd, uint32_t *ticket);

    /* xg_xs (2) */
    int32_t (__stdcall *xg_create_texture_computer)(const void *desc, void **out);
    int32_t (__stdcall *xg_suggest_swizzle_mode)(const void *desc, uint32_t flags, uint32_t *out);

    /* xmem (12) */
    void *  (__stdcall *xmem_alloc)(size_t size, uint64_t attributes);
    void *  (__stdcall *xmem_alloc_default)(size_t size, uint64_t attributes);
    int32_t (__stdcall *xmem_allocate_physical_pages)(uint64_t flags, size_t *count, size_t *pages);
    void    (__stdcall *xmem_free)(void *address, uint64_t attributes);
    void    (__stdcall *xmem_free_default)(void *address, uint64_t attributes);
    int32_t (__stdcall *xmem_free_physical_pages)(size_t count, const size_t *pages);
    int32_t (__stdcall *xmem_get_working_set_statistics)(uint32_t which, NviXMemWorkingSetStatistics *out);
    int32_t (__stdcall *xmem_is_tools_mem_available)(void);
    void *  (__stdcall *xmem_map_physical_pages)(void *address, size_t count, const size_t *pages);
    int32_t (__stdcall *xmem_map_physical_pages_scatter)(void *const *addresses, size_t count, const size_t *pages);
    int32_t (__stdcall *xmem_transfer_memory)(uint32_t kind, size_t size);
    void *  (__stdcall *xmem_virtual_alloc)(void *base, size_t size, uint32_t kind, uint64_t flags, uint32_t protect);

    /* amd_fidelityfx_loader_xbox (4) */
    uint32_t(__stdcall *ffx_create_context)(void *ctx, void *desc, const void *allocator);
    uint32_t(__stdcall *ffx_destroy_context)(void *ctx, const void *allocator);
    uint32_t(__stdcall *ffx_dispatch)(void *ctx, const void *desc);
    uint32_t(__stdcall *ffx_query)(void *ctx, void *desc);

    /* XSystem PC primitives (2) */
    uint32_t(__stdcall *xsystem_get_device_type)(void);
    NviXSystemAnalyticsInfo *(__stdcall *xsystem_get_analytics_info)(NviXSystemAnalyticsInfo *out);

    /* CLWB publish hook (1) */
    void    (__stdcall *on_clwb_range)(uint64_t base, uint64_t limit);

    /* Step 1 + Step 2 SGA baked detours (30) */
    uint32_t(__stdcall *sga_bind_draw_vertex_streams_33cc0)(const uint8_t *geom, const uint32_t *mask_ptr);
    void    (__stdcall *sga_bind_shader_params_4da8bd0)(const uint8_t *mat, uint8_t *ctx, const uint8_t *bc);
    void    (__stdcall *sga_clear_bound_slots_4da9ec0)(uint8_t *ctx);
    void    (__stdcall *sga_copy_cbv_gated_4fd2bf0)(uint8_t *table_base, uint32_t entry, const uint8_t *obj);
    void    (__stdcall *sga_copy_srv_gated_4fd2b50)(uint8_t *table, const uint32_t *entry_ptr, const uint8_t *obj);
    void    (__stdcall *sga_copy_uav_gated_4fd2c60)(uint8_t *table, const uint32_t *entry_ptr, const uint8_t *obj);
    void    (__stdcall *sga_dispatch_cmp_list_13e340)(uint8_t *ctx, uint32_t x, uint32_t y, uint32_t z);
    void    (__stdcall *sga_dispatch_gfx_list_56a20)(uint8_t *ctx, uint32_t x, uint32_t y, uint32_t z);
    void    (__stdcall *sga_dispatch_mesh_555e640)(uint8_t *ctx, uint32_t count);
    void    (__stdcall *sga_draw_bfa70)(uint8_t *ctx, uint32_t count, uint32_t instance_count, uint32_t start);
    void    (__stdcall *sga_draw_indexed_248ce00)(uint8_t *ctx, uint32_t index_count, uint32_t instance_count, uint32_t start_index, int32_t base_vertex);
    void    (__stdcall *sga_draw_indexed_single_274750)(uint8_t *ctx, uint32_t index_count, uint32_t start_index, int32_t base_vertex);
    void    (__stdcall *sga_fill_cmp_tables_4eec8e0)(uint8_t *ctx, const uint8_t *layout, uint8_t *table_dst);
    void    (__stdcall *sga_fill_gfx_tables_4d9efd0)(uint8_t *ctx, const uint8_t *layout, uint8_t *table_dst);
    void    (__stdcall *sga_flush_cmp_state_cmp_list_248c6b0)(uint8_t *ctx);
    void    (__stdcall *sga_flush_cmp_state_gfx_list_248c2a0)(uint8_t *ctx);
    void    (__stdcall *sga_flush_gfx_root_args_32130)(uint8_t *ctx, uint64_t dirty);
    void    (__stdcall *sga_flush_gfx_state_32520)(uint8_t *ctx, uint64_t dirty);
    void    (__stdcall *sga_indirect_dispatch_cmp_heap_248cd20)(uint8_t *ctx, uint64_t address);
    void    (__stdcall *sga_indirect_dispatch_cmp_item_94360)(uint8_t *ctx, const uint8_t *item, uint32_t extra);
    void    (__stdcall *sga_indirect_dispatch_heap_248cbe0)(uint8_t *ctx, uint64_t address, uint32_t offset);
    void    (__stdcall *sga_indirect_dispatch_item_248ca90)(uint8_t *ctx, const uint8_t *item, uint32_t extra);
    void    (__stdcall *sga_indirect_draw_heap_248d1b0)(uint8_t *ctx, uint64_t address);
    void    (__stdcall *sga_indirect_draw_indexed_heap_248d500)(uint8_t *ctx, uint64_t address);
    void    (__stdcall *sga_indirect_draw_indexed_item_248d350)(uint8_t *ctx, const uint8_t *item, uint32_t extra);
    void    (__stdcall *sga_indirect_draw_item_248d000)(uint8_t *ctx, const uint8_t *item, uint32_t extra);
    void    (__stdcall *sga_indirect_mesh_heap_555e800)(uint8_t *ctx, uint64_t address);
    void    (__stdcall *sga_indirect_mesh_item_4e33e10)(uint8_t *ctx, const uint8_t *item, uint32_t extra);
    void    (__stdcall *sga_reapply_cached_state_575f0)(uint8_t *ctx);
    void    (__stdcall *sga_set_cached_resource_248c140)(uint8_t *ctx, size_t object);
} NviHalVtable;

#ifdef __cplusplus
}
#endif

#endif /* NATIVE_VI_HAL_H */
