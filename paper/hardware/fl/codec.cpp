// Memory source/sink for the upstream single-column FFOR writer and reader.
#include "fls/connection.hpp"
#include "fls/encoder/encoder.hpp"
#include "fls/table/table.hpp"
#include "fls/info.hpp"
#include "fls/expression/interpreter.hpp"
#include "fls/expression/expression_executor.hpp"
#include "fls/expression/physical_expression.hpp"
#include "fls/file/file_footer.hpp"
#include "fls/file/file_header.hpp"
#include "fls/footer/table_descriptor.hpp"
#include "fls/reader/rowgroup_reader.hpp"
#include "fls/table/rowgroup.hpp"
#include <array>
#include <cstring>
#include <stdexcept>

namespace prmq_fls_hook { thread_local bool adaptive=false,simd=true; }
using namespace fastlanes;
#ifdef HARDWARE_TAIL
extern unsigned batch_pages;
constexpr size_t values_per_page=1024;
#else
constexpr size_t pages=32, values_per_page=1024, count=pages*values_per_page;
#endif

extern "C" size_t codec_encode(const uint32_t* src, unsigned char* dst,int adaptive,int simd) {
    prmq_fls_hook::adaptive=adaptive;
    prmq_fls_hook::simd=simd;
    return Encoder::encode_i32_memory(src,dst);
}
size_t Encoder::encode_i32_memory(const uint32_t* src, unsigned char* dst) {
#ifdef HARDWARE_TAIL
    const size_t pages=batch_pages, count=pages*values_per_page;
#endif
    Connection conn;
    conn.force_schema({OperatorToken::EXP_FFOR_I32}).inline_footer().set_n_vectors_per_rowgroup(pages);
    RowgroupDescriptorT schema;
    auto cd=std::make_unique<ColumnDescriptorT>();
    cd->name="v"; cd->data_type=DataType::INT32;
    cd->encoding_rpn=std::make_unique<RPNT>();
    cd->max=std::make_unique<BinaryValueT>();
    schema.m_column_descriptors.emplace_back(std::move(cd));
    auto group=std::make_unique<Rowgroup>(schema,conn);
    group->n_tup=count;
    auto &input=*std::get<std::unique_ptr<col_i32>>(group->internal_rowgroup[0]);
    input.data.resize(count);
    std::memcpy(input.data.data(),src,count*sizeof(*src));
    input.null_map_arr.resize(count);
    conn.m_table=std::make_unique<Table>(conn);
    conn.m_table->m_rowgroups.emplace_back(std::move(group));
    conn.prepare_table();
    conn.spell();
    auto& table=*conn.m_table_descriptor;
    auto& rg=table.m_rowgroup_descriptors.at(0);
    auto& col=rg->m_column_descriptors.at(0);
    auto& cols=conn.m_table->GetRowgroup(0).internal_rowgroup;
    Buf body;
    InterpreterState state;
    auto expr=Interpreter::Encoding::Interpret(*col,cols,state);
    for(n_t page=0;page<pages;++page) {
        expr->PointTo(page);
        ExprExecutor::execute(*expr,page);
    }
    expr->Finalize();
    std::array<uint8_t,sizeof(entry_point_t)*(32+1)> offsets{};
    expr->Flush(body,*col,offsets.data());
    rg->m_n_vec=pages;
    rg->m_n_tuples=count;
    rg->m_size=body.Size();
    rg->m_offset=sizeof(FileHeader);
    table.m_table_binary_size=rg->m_offset+rg->m_size;

    FileHeader header{};
    header.magic_bytes=Info::get_magic_bytes();header.version=Info::get_version_bytes();
    header.settings.inline_footer=FLS_TRUE;
    flatbuffers::FlatBufferBuilder builder(1024);
    builder.Finish(TableDescriptor::Pack(builder,&table));
    const FileFooter footer{table.m_table_binary_size,builder.GetSize(),Info::get_magic_bytes()};
    std::memcpy(dst,&header,sizeof header);
    std::memcpy(dst+sizeof header,body.data(),body.Size());
    std::memcpy(dst+footer.table_descriptor_offset,builder.GetBufferPointer(),builder.GetSize());
    std::memcpy(dst+footer.table_descriptor_offset+builder.GetSize(),&footer,sizeof footer);
    return table.m_table_binary_size+builder.GetSize()+sizeof footer;
}
extern "C" void codec_decode(const unsigned char* src,size_t bytes,uint32_t* dst,int adaptive,int simd) {
#ifdef HARDWARE_TAIL
    const size_t pages=batch_pages, count=pages*values_per_page;
#endif
    prmq_fls_hook::adaptive=adaptive;
    prmq_fls_hook::simd=simd;
    if(bytes<sizeof(FileHeader)+sizeof(FileFooter)) throw std::runtime_error("truncated FLS file");
    FileFooter footer; std::memcpy(&footer,src+bytes-sizeof footer,sizeof footer);
    FileHeader header; std::memcpy(&header,src,sizeof header);
    if(header.magic_bytes!=Info::get_magic_bytes() || footer.magic_bytes!=Info::get_magic_bytes() ||
       !header.settings.inline_footer || footer.table_descriptor_offset>bytes-sizeof footer ||
       footer.table_descriptor_size!=bytes-sizeof footer-footer.table_descriptor_offset)
        throw std::runtime_error("invalid FLS envelope");
    auto off=footer.table_descriptor_offset;
    auto table=TableDescriptorHandle::FromBytes({src+off,src+bytes-sizeof footer});
    auto* rg=table->m_rowgroup_descriptors()->Get(0);
    if(rg->m_offset()>off || rg->m_size()!=off-rg->m_offset() || rg->m_n_vec()!=pages ||
       rg->m_n_tuples()!=count) throw std::runtime_error("invalid rowgroup");
    Connection connection;
    auto* p=reinterpret_cast<std::byte*>(const_cast<uint8_t*>(src+rg->m_offset()));
    RowgroupReader reader({p,rg->m_size()},*rg,connection);
    auto decoded=reader.materialize();
    const auto &col=std::get<std::unique_ptr<col_i32>>(decoded->internal_rowgroup.at(0));
    if(col->data.size()!=count) throw std::runtime_error("unexpected row count");
    std::memcpy(dst,col->data.data(),count*sizeof(*dst));
}
