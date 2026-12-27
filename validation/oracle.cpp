// Test-only executable. Never linked to a PocketMoE target.
#include "llama.h"
#include "gguf.h"
#include <algorithm>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <set>
#include <vector>
#include <cstring>
#include <chrono>
namespace fs=std::filesystem;
static fs::path out;

static void check(bool value, const char *message) {
    if (!value) throw std::runtime_error(message);
}
static void write_bytes(fs::path dest,const void * ptr,size_t n) {
    std::ofstream f(dest,std::ios::binary);
    check(bool(f.write(static_cast<const char*>(ptr),n)),"write failed");
}
static std::string read_file(fs::path path) {
    std::ifstream in(path,std::ios::binary);
    check(in.good(),"missing prompt file");
    return {std::istreambuf_iterator<char>(in),{}};
}
static void rows(const char * model) {
    gguf_context *g=gguf_init_from_file(model,{true,nullptr});
    check(g,"bad model");
    std::ifstream in(model,std::ios::binary);
    std::set<int> seen;
    for(int i=0;i<gguf_get_n_tensors(g);++i) {
        auto type=gguf_get_tensor_type(g,i);
        if (!seen.insert(type).second) continue;
        auto n=gguf_get_tensor_ne(g,i)[0];
        auto len=ggml_row_size(type,n);
        std::vector<char> bytes(len);
        in.seekg(gguf_get_data_offset(g)+gguf_get_tensor_offset(g,i));
        check(bool(in.read(bytes.data(),len)),"short row");
        std::vector<float> dst(n);
        if(type==GGML_TYPE_F32) std::memcpy(dst.data(),bytes.data(),len);
        else ggml_get_type_traits(type)->to_float(bytes.data(),dst.data(),n);
        auto stem=std::to_string(type);
        write_bytes(out/(stem+".bin"),bytes.data(),len);
        write_bytes(out/(stem+".f32"),dst.data(),n*sizeof(float));
    }
    gguf_free(g);
}
static bool probe(ggml_tensor *t,bool ask,void*) {
    std::string name=t->name;
    if(ask) return t->type==GGML_TYPE_F32 && ggml_is_contiguous(t) &&
        (name.rfind("l_last-",0)==0 || name=="result_norm" || name=="attn_pregate-3" ||
         name=="linear_attn_out-0" || name=="ffn_out-0" || name=="ple_gated_value-1" ||
         name=="hc_mixed-0" || name=="final_output-0" || name=="linear_attn_qkvz-0");
    std::vector<float> dst(ggml_nelements(t));
    ggml_backend_tensor_get(t,dst.data(),0,ggml_nbytes(t));
    write_bytes(out/(name+".f32"),dst.data(),dst.size()*sizeof(float));
    return true;
}
int main(int argc,char **argv) try {
    check(argc>=3,"oracle MODEL DIRECTORY [PROMPT.txt STEPS [TURN2.txt]]");
    out=argv[2];fs::create_directories(out);
    llama_backend_init();
    if(argc==3){ rows(argv[1]);return 0; }
    check(argc==5||argc==6,"bad args");
    auto mp=llama_model_default_params();
    mp.load_mode=LLAMA_LOAD_MODE_MMAP;
    mp.lazy_mode=LLAMA_LAZY_MODE_ON;
    mp.n_gpu_layers=0;mp.load_mtp=false;
    auto model=llama_model_load_from_file(argv[1],mp);
    check(model,"model load failed");
    auto vocab=llama_model_get_vocab(model);
    const int steps=std::stoi(argv[4]);
    check(steps>0 && steps<=2048,"invalid steps");
    auto cp=llama_context_default_params();
    cp.n_ctx=98304;cp.n_ubatch=cp.n_batch=256;cp.n_threads=cp.n_threads_batch=8;
    cp.n_outputs_max=1;cp.n_rs_seq=4;
    cp.type_k=cp.type_v=GGML_TYPE_Q4_0;
    cp.flash_attn_type=LLAMA_FLASH_ATTN_TYPE_ENABLED;
    if(std::getenv("PMOE_PROBE")) cp.cb_eval=probe;
    auto c=llama_init_from_model(model,cp);
    check(c,"context creation failed");
    auto b=llama_batch_ext_init(c);
    int pos=0;
    auto eval=[&](const llama_token *ids,int count){
        while(count>0){
            // Match the standalone reference's per-token execution. Larger
            // prefill batches can select a different Flash Attention kernel.
            int size=std::min(count,std::getenv("PMOE_SERIAL") ? 1 : 256);
            llama_batch_ext_clear(b);
            for(int i=0;i<size;++i){
                check(llama_batch_ext_add_token(b,0,ids[i])==i&&llama_batch_ext_set_pos(b,i,&pos)&&
                      llama_batch_ext_set_output_logits(b,i,i==size-1),"invalid batch");
                ++pos;
            }
            check(llama_process(c,LLAMA_PROCESS_TYPE_DECODE,b)==0,"decode failed");
            ids+=size;count-=size;
            if(pos%128==0)std::cerr<<"oracle depth "<<pos<<"\n";
        }
    };
    std::ofstream tokens(out/"tokens.txt");
    std::ofstream timing(out/"timing.jsonl");
    using Clock = std::chrono::steady_clock;
    for(int turn=0;turn<(argc==6?2:1);++turn){
        auto text=read_file(argv[turn?5:3]);
        std::vector<llama_token> ids(text.size()+256);
        int n=llama_tokenize(vocab,text.data(),int(text.size()),ids.data(),int(ids.size()),false,true);
        check(n>0,"tokenization failed");
        for(int i=0;i<n;++i)tokens<<ids[i]<<" ";
        tokens<<"\n";
        const int prefix=pos;
        auto start=Clock::now();
        eval(ids.data(),n);
        llama_synchronize(c);
        double prefill_s=std::chrono::duration<double>(Clock::now()-start).count(),decode_s=0;
        for(int step=0;step<steps;++step){
            auto logits=llama_get_logits_ith(c,-1);
            int nv=llama_vocab_n_tokens(vocab);
            llama_token token=int(std::max_element(logits,logits+nv)-logits);
            write_bytes(out/("logits-"+std::to_string(turn)+"-"+std::to_string(step)+".f32"),logits,nv*4);
            tokens<<token<<" ";
            if(step+1<steps || (turn==0&&argc==6)) {
                start=Clock::now();
                eval(&token,1);
                llama_synchronize(c);
                if(step+1<steps) decode_s+=std::chrono::duration<double>(Clock::now()-start).count();
            }
        }
        tokens<<"\n";
        timing<<"{\"capacity\":98304,\"prompt_tokens\":"<<n<<",\"prefix\":"<<prefix
              <<",\"prefill_s\":"<<prefill_s<<",\"timed_decode_tokens\":"<<steps-1
              <<",\"decode_s\":"<<decode_s<<"}\n";
    }
    llama_batch_ext_free(b);llama_free(c);llama_model_free(model);llama_backend_free();
} catch(const std::exception& e) { std::cerr<<e.what()<<"\n";return 1; }
