# MMPathReview
Official code repository for MMPathReview

## How to use Pipeline
To be filled.

## Models implemented
List of available models. More to description to follow.

### Patch Encoder - Embedding Extraction
- [x] KEEP
- [x] CONCHv1.5
- [x] Virchow2
- [x] MUSK
- [x] Prov-Gigapath

### Slide Encoder - Embedding Extraction
- [x] PRISM
- [x] TITAN
- [x] Prov-Gigapath
### Text Encoder - Report embedding extraction
- [x] KEEP
- [x] PRISM
- [x] TITAN
- [x] MUSK
- [x] WSI-LLaVa

### Report generation
- [ ] PRISM (?)
- [/] WSI-LLaVa [WIP]
- [/] MedGemma 1.5 [WIP]
- [ ] PathOrchestra

## Observability
Not yet tested

## Env variables
- MUSK tokenizer [MUSK](https://huggingface.co/xiangjx/musk) download tokenizer.spm and define the path to it a MUSK_TOKENIZER_PATH
- WSI LLaVa weights [WSI_LLaVa](https://huggingface.co/Lucas-yuc/wsi-llava-v1.5-7b-14) download the weights and define the path to it a WSI_LLAVA_WEIGHTS_PATH
## How to implement your own models
To be added

CWE-605

## FAQ
Why is llava inside the folder?
- LLaVa [LLaVa](https://github.com/haotian-liu/LLaVA) requires tokenizers==0.15.0 and medgemma requires==0.21.0 which is a dependency conflict, so
we manually had to put LLaVa inside the repo
## TODO list:
