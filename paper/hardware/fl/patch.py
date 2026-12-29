from pathlib import Path
import sys
u=Path(sys.argv[1])
def change(file, old, new):
    p=u/file
    s=p.read_text()
    if new in s: return
    assert s.count(old)==1,file
    p.write_text(s.replace(old,new))
for f in ['encoding_operator','decoding_operator']:
    change('src/expression/'+f+'.cpp','#include <cstdint>' if f.startswith('dec') else '#include "fls/ffor.hpp"',('#include <cstdint>' if f.startswith('dec') else '#include "fls/ffor.hpp"')+'\n#include "fls/prmq_hook.hpp"')
x='generated::ffor::fallback::scalar::ffor(in_p, bitpacked_arr, *bw, base);'
change('src/expression/encoding_operator.cpp',x,'''if constexpr (std::is_same_v<PT,uint32_t>) {
        if (prmq_fls_hook::adaptive) {
            // One marker in the ordinary width segment preserves stock decoding of fixed vectors.
            uint8_t payload[2 + 1024 * 5];
            const uint8_t marker=255;
            const size_t bytes = prmq_fls_hook::simd
                ? prmq_fl_vector::encode(in_p, *base, payload)
                : prmq_fl_scalar::encode(in_p, *base, payload);
            bitwidth_segment->Flush(&marker,1);
            base_segment->Flush(base,sizeof(PT));
            bitpacked_segment->Flush(payload,bytes);
            return;
        }
        if (!prmq_fls_hook::simd) prmq_fl_scalar::native_pack(in_p,bitpacked_arr,*bw,base);
        else '''+x+'''
    } else '''+x)
x='generated::unffor::fallback::scalar::unffor(in_p, unffored_data, bw, base_p);'
change('src/expression/decoding_operator.cpp',x,'''if constexpr (std::is_same_v<PT,uint32_t>) {
        if (bw==255) {
            uint32_t base; std::memcpy(&base,base_p,sizeof(base));
            const auto* payload = reinterpret_cast<const uint8_t*>(in_p);
            if(prmq_fls_hook::simd) prmq_fl_vector::decode(payload,base,unffored_data);
            else prmq_fl_scalar::decode(payload,base,unffored_data);
            return;
        }
        if (!prmq_fls_hook::simd) prmq_fl_scalar::native_unpack(in_p,unffored_data,bw,base_p);
        else '''+x+'''
    } else '''+x)
# Memory overload keeps the official expression interpreter, reader and materializer.
h='src/include/fls/reader/rowgroup_reader.hpp'
anchor='~RowgroupReader();'
change(h,anchor,anchor+'''
    RowgroupReader(span<std::byte> storage, const RowgroupDescriptor& descriptor, Connection& connection);
    void init_decode_expressions();''')
cpp='src/reader/rowgroup_reader.cpp'
anchor='// init level 1 expression'
change(cpp,anchor,'''init_decode_expressions();
}

RowgroupReader::RowgroupReader(span<std::byte> storage, const RowgroupDescriptor& descriptor, Connection& connection)
    : m_connection(connection), m_rowgroup_descriptor(descriptor) {
    m_rowgroup_view = make_unique<RowgroupView>(storage, descriptor);
    init_decode_expressions();
}

void RowgroupReader::init_decode_expressions() {
    '''+anchor)
change('src/include/fls/encoder/encoder.hpp',
       'static void encode(const Connection& connection, const path& file_path);',
       'static void encode(const Connection& connection, const path& file_path);\n'
       '    static std::size_t encode_i32_memory(const uint32_t* src, unsigned char* dst);')
