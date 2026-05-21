# MMPathReview
Official code repository for MMPathReview. A review of the performarce of Histopathological foundation models on three tasks:
- Cross-modal retrieval
- Visual question answering
- Report Generation


## How to use Pipeline
To be filled.

## Models implemented
List of available models. More to description to follow.

### Patch Encoder - Embedding Extraction
- [x] KEEP
- [x] PLIP
- [x] PathCLIP
- [x] BioMedCLIP
- [x] QuiltNet
- [x] Patho-R1
- [x] PLIP
- [x] CONCHv1
- [x] CONCHv1.5
- [x] Virchow
- [x] MUSK
- [x] Prov-Gigapath
- [x] HistGen (DINOv2 modified)

### Slide Encoder - Embedding Extraction
- [x] PRISM
- [x] TITAN
- [x] Prov-Gigapath

### Text Encoder - Report embedding extraction
- [x] KEEP
- [x] PLIP
- [x] PathCLIP
- [x] BioMedCLIP
- [x] QuiltNet
- [x] Patho-R1
- [x] CONCHv1
- [x] PRISM
- [x] TITAN
- [x] MUSK

### Report generation
- [x] WSI-LLaVa
- [x] HistGen
- [x] MedGemma 1.5 4B


## Run with Docker
The code can be built as a docker image and then ran, follow these steps
```
git clone https://github.com/CVBLab/MMPathReview
cd MMPathReview
docker build -t <name>:<tag> .
...
```

## How to implement your own models
To be added

CWE-605


## TODO list:
- Change env variable "WSI_Directory" to accept a list of directories
- Check with PyDantic if model is supported in selected pipeline
