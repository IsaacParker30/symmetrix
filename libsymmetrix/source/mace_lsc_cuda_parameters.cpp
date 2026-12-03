#include "mace_cuda_packing.hpp"
#include "mace_lsc_model.hpp"


size_t LSCCudaArray::size() const
{
    return shape.empty()?0:std::accumulate(shape.begin(),shape.end(),size_t(1),std::multiplies<size_t>());
}
size_t LSCCudaArray::bytes() const
{
    return size()*(dtype=="float64"?8:dtype=="float16"?2:4);
}
const void* LSCCudaArray::data() const
{
    return std::visit([](const auto& v)->const void* {return v.data();},values);
}
void* LSCCudaArray::data()
{
    return std::visit([](auto& v)->void* {return v.data();},values);
}
size_t LSCCudaParameters::bytes() const
{
    size_t sum=0;for(const auto& [name,array]:arrays)sum+=array.bytes();return sum;
}

LSCCudaParameters prepare_lsc_cuda_parameters(const std::string& filename,const std::string& precision)
{
    if (precision!="float32" and precision!="float32-mixed") error("precision must be float32 or float32-mixed");
    const auto host=read_validated_lsc_model(filename);
    const auto& j=host.document;
    const auto formal=numbers(j.at("formal_charges"));
    const auto& ox=j.at("oxidation_state_mixer").at("embedding");
    auto initial=oxidation_embeddings(ox,formal);
    const auto base=numbers(j.at("node_embedding"));
    for(size_t i=0;i<initial.size();++i)initial[i]+=base[i];
    auto model=pack_cuda_backbone(j,precision,initial);
    const size_t species=model.num_elements;
    embedding(model,"oxidation_state_mixer.embedding",ox);
    for(int t=0;t<2;++t) {
        const auto number=std::to_string(t);
        const auto& source=j.at("sources")[t];const auto prefix="sources."+number;
        embedding(model,prefix+".oxidation_embedding",source.at("oxidation_embedding"));
        real(model,prefix+".conditioning_embedding",{species,128},oxidation_embeddings(source.at("oxidation_embedding"),formal));
        for(int l=0;l<2;++l) {
            const auto name=prefix+".oxidation."+std::to_string(l);
            real(model,name,{128,128},source.at("oxidation")[l]);mixed_matrix(model,name,128,128);
        }
        for(const std::string name:{"linear1","linear2","transfer_readout","multipoles"})linear(model,prefix+"."+name,source.at(name));
        convolution(model,prefix+".conv_tp",source.at("conv_tp"));
        real(model,prefix+".transfer_scale",{1},source.at("transfer_scale"));
        radial(model,prefix+".radial",source.at("radial_spline_values"),source.at("radial_spline_derivs"),source.at("radial_weights"),false);
    }
    return model;
}
