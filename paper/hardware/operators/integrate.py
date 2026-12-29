"""Generate the test-only operator translation unit from the pinned upstream tree."""
import sys
from pathlib import Path
src,dst=map(Path,sys.argv[1:])
s=src.read_text()
def change(old,new):
    global s
    if s.count(old)!=1:raise ValueError('Unexpected FL source '+old)
    s=s.replace(old,new)
change('#include "fls/prmq_hook.hpp"','#include "fls/prmq_hook.hpp"\n#include "batch.hpp"')
change('''            if(prmq_fls_hook::simd) prmq_fl_vector::decode(payload,base,unffored_data);
            else prmq_fl_scalar::decode(payload,base,unffored_data);''',
       '''            prmq_batch::decode(*this,vec_idx,payload,base);''')
change('return unffored_data;', '''if constexpr (std::is_same_v<PT,uint32_t>) {
        if(v3_mode>=2 && prmq_batch::pending.owner==this)
            return prmq_batch::pending.current;
    }
    return unffored_data;''')
# Clear any prior owner before materializing a fixed page in a mixed sequence.
change('if (!prmq_fls_hook::simd) prmq_fl_scalar::native_unpack', '''if(v3_mode>=2) prmq_batch::pending.owner=nullptr;
        if (!prmq_fls_hook::simd) prmq_fl_scalar::native_unpack''')
dst.write_text(s)
