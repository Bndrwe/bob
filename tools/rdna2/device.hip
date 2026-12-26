// Freestanding device declarations for COMGR. No host HIP SDK is required.
// These kernels use a fixed 8x8 local workgroup, matched by winhip.rs.
#define __device__ __attribute__((device))
#define __host__ __attribute__((host))
#define __global__ __attribute__((global))
#define __forceinline__ inline __attribute__((always_inline))
#define INLINE __device__ __forceinline__

struct alignas(16) float4 { float x, y, z, w; };
struct alignas(16) uint4 { unsigned x, y, z, w; };
struct alignas(4) uchar4 { unsigned char x, y, z, w; };
INLINE float4 make_float4(float x, float y, float z, float w) { return {x,y,z,w}; }
INLINE uchar4 make_uchar4(unsigned char x, unsigned char y, unsigned char z, unsigned char w) {
    return {x,y,z,w};
}
struct Coord { unsigned x,y; };
#define blockDim (Coord{8u,8u})
#define blockIdx (Coord{__builtin_amdgcn_workgroup_id_x(),__builtin_amdgcn_workgroup_id_y()})
#define threadIdx (Coord{__builtin_amdgcn_workitem_id_x(),__builtin_amdgcn_workitem_id_y()})
INLINE unsigned min(unsigned a, unsigned b) { return a < b ? a : b; }
INLINE unsigned max(unsigned a, unsigned b) { return a > b ? a : b; }
INLINE unsigned __float_as_uint(float v) { return __builtin_bit_cast(unsigned,v); }
INLINE float __uint_as_float(unsigned v) { return __builtin_bit_cast(float,v); }
#define sqrtf __builtin_sqrtf
#define rsqrtf __builtin_amdgcn_rsqf
#define fabsf __builtin_fabsf
#define fmaxf __builtin_fmaxf
#define fminf __builtin_fminf
#define copysignf __builtin_copysignf
#define floorf __builtin_floorf

// Use AMD's full precision device math functions. Keep strict float semantics:
// the path state and some material indices are bit-cast into float channels.
#define OCML_UNARY(name) extern "C" __device__ float __ocml_##name##_f32(float); \
    INLINE float name##f(float x) { return __ocml_##name##_f32(x); }
#define OCML_BINARY(name) extern "C" __device__ float __ocml_##name##_f32(float,float); \
    INLINE float name##f(float x, float y) { return __ocml_##name##_f32(x,y); }
OCML_UNARY(sin)
OCML_UNARY(cos)
OCML_UNARY(exp)
OCML_UNARY(log)
OCML_BINARY(pow)
OCML_BINARY(atan2)
