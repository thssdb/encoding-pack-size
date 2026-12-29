#pragma once
// Darwin's libc exports fls(int). Include its declaration before namespacing upstream FLS.
#ifdef __APPLE__
#pragma push_macro("fls")
#undef fls
#include <strings.h>
#pragma pop_macro("fls")
#endif
