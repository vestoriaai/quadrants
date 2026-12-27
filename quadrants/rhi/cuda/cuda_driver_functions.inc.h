// clang-format off

// Driver
PER_CUDA_FUNCTION(init, cuInit, int);

// Device management
PER_CUDA_FUNCTION(device_get_count, cuDeviceGetCount, int *);
PER_CUDA_FUNCTION(device_get, cuDeviceGet, void *, void *);
PER_CUDA_FUNCTION(device_get_name, cuDeviceGetName, char *, int, void *);
PER_CUDA_FUNCTION(device_get_attribute, cuDeviceGetAttribute, int *, uint32, void *);
PER_CUDA_FUNCTION(device_get_default_mem_pool, cuDeviceGetDefaultMemPool, void **, void *);


// Context management
PER_CUDA_FUNCTION(context_create, cuCtxCreate_v2, void*, int, void *);
PER_CUDA_FUNCTION(context_set_current, cuCtxSetCurrent, void *);
PER_CUDA_FUNCTION(context_get_current, cuCtxGetCurrent, void **);
PER_CUDA_FUNCTION(primary_context_retain, cuDevicePrimaryCtxRetain, void **, int);
PER_CUDA_FUNCTION(context_set_limit, cuCtxSetLimit, int, std::size_t);

// Stream management
PER_CUDA_FUNCTION(stream_create, cuStreamCreate, void **, uint32);
PER_CUDA_FUNCTION(stream_destroy, cuStreamDestroy_v2, void *);

// Memory management
PER_CUDA_FUNCTION(memcpy_host_to_device, cuMemcpyHtoD_v2, void *, void *, std::size_t);
PER_CUDA_FUNCTION(memcpy_device_to_host, cuMemcpyDtoH_v2, void *, void *, std::size_t);
PER_CUDA_FUNCTION(memcpy_device_to_device, cuMemcpyDtoD_v2, void *, void *, std::size_t);
PER_CUDA_FUNCTION(memcpy_host_to_device_async, cuMemcpyHtoDAsync_v2, void *, void *, std::size_t, void *);
PER_CUDA_FUNCTION(memcpy_device_to_device_async, cuMemcpyDtoDAsync_v2, void *, void *, std::size_t, void *);
PER_CUDA_FUNCTION(graph_upload, cuGraphUpload, void *, void *);
PER_CUDA_FUNCTION(memcpy_device_to_host_async, cuMemcpyDtoHAsync_v2, void *, void *, std::size_t, void *);
PER_CUDA_FUNCTION(malloc, cuMemAlloc_v2, void **, std::size_t);
PER_CUDA_FUNCTION(malloc_async_impl, cuMemAllocAsync, void **, std::size_t, void *);
PER_CUDA_FUNCTION(malloc_managed, cuMemAllocManaged, void **, std::size_t, uint32);
PER_CUDA_FUNCTION(memset, cuMemsetD8_v2, void *, uint8, std::size_t);
PER_CUDA_FUNCTION(memset_async, cuMemsetD8Async, void *, uint8, std::size_t, void *);
PER_CUDA_FUNCTION(memsetd32, cuMemsetD32_v2, void *, uint32, std::size_t);
PER_CUDA_FUNCTION(memsetd32_async, cuMemsetD32Async, void *, uint32, std::size_t, void *);
PER_CUDA_FUNCTION(mem_free, cuMemFree_v2, void *);
PER_CUDA_FUNCTION(mem_free_async_impl, cuMemFreeAsync, void *, void *);
PER_CUDA_FUNCTION(mem_alloc_host, cuMemAllocHost_v2, void **, std::size_t);
PER_CUDA_FUNCTION(mem_free_host, cuMemFreeHost, void *);
PER_CUDA_FUNCTION(mem_advise, cuMemAdvise, void *, std::size_t, uint32, uint32);
PER_CUDA_FUNCTION(mem_get_info, cuMemGetInfo_v2, std::size_t *, std::size_t *);
PER_CUDA_FUNCTION(mem_get_attribute, cuPointerGetAttribute, void *, uint32, void *);
PER_CUDA_FUNCTION(mem_pool_set_attribute, cuMemPoolSetAttribute, void *, uint32, void *);
PER_CUDA_FUNCTION(mem_pool_trim_to, cuMemPoolTrimTo, void *, std::size_t);

// Module and kernels
PER_CUDA_FUNCTION(module_get_function, cuModuleGetFunction, void **, void *, const char *);
PER_CUDA_FUNCTION(module_load_data_ex, cuModuleLoadDataEx, void **, const char *,
                  uint32, uint32 *, void **)
PER_CUDA_FUNCTION(launch_kernel, cuLaunchKernel, void *, uint32, uint32, uint32,
                  uint32, uint32, uint32, uint32, void *, void **, void **);
PER_CUDA_FUNCTION(kernel_get_attribute, cuFuncGetAttribute, int *, uint32, void *);
PER_CUDA_FUNCTION(kernel_get_occupancy, cuOccupancyMaxActiveBlocksPerMultiprocessor, int *, void *, int, size_t);
PER_CUDA_FUNCTION(kernel_set_attribute, cuFuncSetAttribute, void *, CUfunction_attribute_enum, int);


// Context management
PER_CUDA_FUNCTION(context_synchronize, cuCtxSynchronize);

// Stream management
PER_CUDA_FUNCTION(stream_synchronize, cuStreamSynchronize, void *);
PER_CUDA_FUNCTION(stream_wait_event, cuStreamWaitEvent, void *, void *, uint32);

// Event management
PER_CUDA_FUNCTION(event_create, cuEventCreate, void **, uint32)
PER_CUDA_FUNCTION(event_destroy, cuEventDestroy, void *)
PER_CUDA_FUNCTION(event_record, cuEventRecord, void *, void *)
PER_CUDA_FUNCTION(event_synchronize, cuEventSynchronize, void *);
PER_CUDA_FUNCTION(event_elapsed_time, cuEventElapsedTime, float *, void *, void *);

// Vulkan interop
PER_CUDA_FUNCTION(import_external_memory, cuImportExternalMemory, CUexternalMemory*, CUDA_EXTERNAL_MEMORY_HANDLE_DESC*)
PER_CUDA_FUNCTION(external_memory_get_mapped_buffer,cuExternalMemoryGetMappedBuffer,CUdeviceptr *, CUexternalMemory, const CUDA_EXTERNAL_MEMORY_BUFFER_DESC *)
PER_CUDA_FUNCTION(external_memory_get_mapped_mipmapped_array,cuExternalMemoryGetMappedMipmappedArray,CUmipmappedArray *, CUexternalMemory, const CUDA_EXTERNAL_MEMORY_MIPMAPPED_ARRAY_DESC *)
PER_CUDA_FUNCTION(mipmapped_array_get_level,cuMipmappedArrayGetLevel,CUarray *, CUmipmappedArray, unsigned int)
PER_CUDA_FUNCTION(surf_object_create,cuSurfObjectCreate,CUsurfObject *, const CUDA_RESOURCE_DESC *)
PER_CUDA_FUNCTION(signal_external_semaphore_async,cuSignalExternalSemaphoresAsync,const CUexternalSemaphore * , const CUDA_EXTERNAL_SEMAPHORE_SIGNAL_PARAMS * , unsigned int  , CUstream)
PER_CUDA_FUNCTION(wait_external_semaphore_async,cuWaitExternalSemaphoresAsync,const CUexternalSemaphore * , const CUDA_EXTERNAL_SEMAPHORE_WAIT_PARAMS * , unsigned int  , CUstream)
PER_CUDA_FUNCTION(import_external_semaphore, cuImportExternalSemaphore,CUexternalSemaphore * , const CUDA_EXTERNAL_SEMAPHORE_HANDLE_DESC *)

// Graph management
PER_CUDA_FUNCTION(graph_create, cuGraphCreate, void **, uint32);
PER_CUDA_FUNCTION(graph_add_kernel_node, cuGraphAddKernelNode, void **, void *, const void *, std::size_t, const void *);
PER_CUDA_FUNCTION(graph_add_empty_node, cuGraphAddEmptyNode, void **, void *, const void *, std::size_t);
PER_CUDA_FUNCTION(graph_add_node, cuGraphAddNode, void **, void *, const void *, std::size_t, void *);
// D6 (step-graph conditional iteration): inject an already-captured segment
// graph as a child graph node. The node clones the source graph's content, so
// the source cuGraph may be destroyed right after this call succeeds.
PER_CUDA_FUNCTION(graph_add_child_node, cuGraphAddChildGraphNode, void **, void *, const void *, std::size_t, void *);
PER_CUDA_FUNCTION(graph_instantiate, cuGraphInstantiate, void **, void *, void *, char *, std::size_t);
// M194: params-form instantiate (CUDA 13 ABI: cuGraphInstantiateWithParams is
// the only flags-carrying entry point; the exported cuGraphInstantiateWithFlags
// symbol keeps the legacy 5-arg signature, so a flags value must go through the
// CUDA_GRAPH_INSTANTIATE_PARAMS struct). QD_GRAPH_INSTANTIATE_FLAGS selects
// flags; the upload stream is the current context stream so the materialization
// is stream-ordered against the very first graph launch.
PER_CUDA_FUNCTION(graph_instantiate_with_params, cuGraphInstantiateWithParams, void **, void *, void *);
PER_CUDA_FUNCTION(graph_launch, cuGraphLaunch, void *, void *);
PER_CUDA_FUNCTION(graph_destroy, cuGraphDestroy, void *);
PER_CUDA_FUNCTION(graph_exec_destroy, cuGraphExecDestroy, void *);
PER_CUDA_FUNCTION(graph_conditional_handle_create, cuGraphConditionalHandleCreate, void *, void *, void *, uint32, uint32);
// feat/capture-if: body-graph node count (empty-body rejection, warp
// check_conditional_body analog).
PER_CUDA_FUNCTION(graph_get_nodes, cuGraphGetNodes, void *, void **, std::size_t *);
// Whole-step graph capture (cuda bring-up CPU-10 补充 27): stream capture is
// how a recorded multi-kernel segment materializes into one cudaGraph that a
// single cuGraphLaunch replays. mode: 0=Global 1=ThreadLocal 2=Relaxed.
PER_CUDA_FUNCTION(stream_begin_capture, cuStreamBeginCapture, void *, uint32);
PER_CUDA_FUNCTION(stream_end_capture, cuStreamEndCapture, void *, void **);
// D6-R2 (warp-style two-phase capture): query the capturing graph + frontier,
// capture directly INTO a (conditional-body) graph, so the while body holds
// real nodes -- no child-graph indirection.
PER_CUDA_FUNCTION(stream_get_capture_info_v2, cuStreamGetCaptureInfo_v2, void *, uint32 *, unsigned long long *, void **, void ***, std::size_t *);
PER_CUDA_FUNCTION(stream_begin_capture_to_graph, cuStreamBeginCaptureToGraph, void *, void *, const void **, const void *, std::size_t, uint32);
// M197 T3(rev-graph capture): child-graph-node 嵌入后更新捕获前沿 — 窗内后续
// 流序 op 保持对被嵌入子图节点的依赖序(否则排序断裂)。flags: 0=ADD。
PER_CUDA_FUNCTION(stream_update_capture_dependencies, cuStreamUpdateCaptureDependencies, void *, void **, std::size_t, unsigned long long);
// A90 归因窗 (QD_GRAPH_DUMP=1, default-off): 捕获图只读拓扑内省 — dump-only,
// 不参与任何发射/捕获行为。符号面按现役驱动实测校准 (595.99.02): 导出
// cuGraphGetEdges(非 GetDependencies)/cuGraphKernelNodeGetParams/cuFuncGetName,
// 不导出 cuGraphNodeGetName/cuGraphConditionalNodeGetParams。
// [w43 汇合适配] graph_get_nodes 已由 capture-if 侧声明(上行), 此处不再重复。
PER_CUDA_FUNCTION(graph_get_edges, cuGraphGetEdges, void *, void **, void **, std::size_t *);
PER_CUDA_FUNCTION(graph_node_get_type, cuGraphNodeGetType, void *, int *);
PER_CUDA_FUNCTION(graph_kernel_node_get_params, cuGraphKernelNodeGetParams, void *, void *);
PER_CUDA_FUNCTION(func_get_name, cuFuncGetName, void *, char *, std::size_t *);

// JIT linker (for loading condition kernel with cudadevrt)
PER_CUDA_FUNCTION(link_create, cuLinkCreate_v2, uint32, void *, void *, void **);
PER_CUDA_FUNCTION(link_add_data, cuLinkAddData_v2, void *, uint32, void *, std::size_t, const char *, uint32, void *, void *);
PER_CUDA_FUNCTION(link_add_file, cuLinkAddFile_v2, void *, uint32, const char *, uint32, void *, void *);
PER_CUDA_FUNCTION(link_complete, cuLinkComplete, void *, void **, std::size_t *);
PER_CUDA_FUNCTION(link_destroy, cuLinkDestroy, void *);
PER_CUDA_FUNCTION(module_load_data, cuModuleLoadData, void **, const void *);
// clang-format on
