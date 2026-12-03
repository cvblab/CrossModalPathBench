# CrossModalPathBench
Code repository for CrossModalPathBench. A benchmark of the performarce of Histopathological foundation models on the task of Cross-modal retrieval.

## Reproduce results
To reproduce the results, we provide a script ```evaluate_script.py``` ready for reproduction, the script expects the embeddings to be in this structure
```
/
├── results
├── pipeline
│   ├── data
│   ├── src
│   ├── evaluate_script.py
|   └── ...
└── embeddings
    ├── TCGA
    │   ├── image_embeddings
    │   │   ├── plip
    │   │   │   └── 512x512_20x
    │   │   ├── keep
    │   │   │   └── 512x512_20x
    │   │   └── ...
    │   └── report_embeddings
    │       ├── plip
    │       ├── keep
    │       └── ...
    ├── REG2026
    │   ├── image_embeddings
    │   │   ├── plip
    │   │   │   └── 512x512_20x
    │   │   ├── keep
    │   │   │    └── 512x512_20x
    │   │   └── ...
    │   └── report_embeddings
    │       ├── plip
    │       ├── keep
    │       └── ...
    └── HistAI
        ├── image_embeddings
        │   ├── plip
        │   │   └── 512x512_20x
        │   ├── keep
        │   │   └── 512x512_20x
        │   └── ...
        └── report_embeddings
            ├── plip
            ├── keep
            └── ...
```
We recommend building a docker image with the code from this repository. We also provide ```uv.lock``` file to reproduce the virtual environment. To build the docker image and map the retrieval embeddings run the following commands:
```
git clone https://github.com/CVBLab/CrossModalPathBench
cd CrossModalPathBench
docker build -t cmpathbench:1.0.0 .
docker run -it --ipc=host -v /path/to/embeddings:/embeddings  -v /path/to/results:/results cmpathbench:1.0.0
uv run evaluate_script.py
```

## Report Synthesization
For the benchmark, we synthesized reports from REG2026 metadata and HistAI metadata, the resulting reports are at ```/data```. In order to reproduce the resulting reports we give ```synthesize_reports.py``` to reproduce the steps. You will need the REG2026 CoT and HistAI metadata for that, we will not give those files, as you will have to sign up for access in their respective repositories or webpages.
## How to use Pipeline (for lab use)
To run the pipeline to obtain image and text embeddings, we recommend building the docker image
```
git clone https://github.com/CVBLab/CrossModalPathBench
cd CrossModalPathBench
docker build -t <name>:<tag> .
```

The parameters for the pipeline are passed via a ```.env``` file. Since most models are locked behind a HuggingFace token, you need to fill a env file, here we give a template at ```.env.example``` which has all the parameters the pipeline expects. Once filled (not all parameters are required and have preset defaults) run the pipeline with

```
docker run -it --ipc=host --env-file ./.env --gpus <devices> <name>:<tag>
uv run multi_proc_pipeline.py
```

## Models implemented
List of available models.

### Patch Encoders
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

### Slide Encoders
- [x] PRISM
- [x] TITAN
- [x] Prov-Gigapath

### Text Encoder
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

## How to implement your own models
### Basic Config
Add the reference to the model to config/config.py
```python
MODEL_REFERENCE="/reference/model"
```

Add the revision of the model to config/config.py (CWE-494)
```python
MODEL_HASH="model_hash"
```

Add the model to MODEL_DICT and HASH_DICT so that the model can be loaded
```python
MODEL_DICT={
    ...
    "model": MODEL_REFERENCE
    ...
}
```
```python
HASH_DICT={
    ...
    "model": MODEL_HASH
    ...
}
```

Now, add the model to their respective category so that the logic recognizes the model as available and sets up functionality
```python
MP_MODELS=[
    ...
    "model",
    ....
]
```
Next define the image transforms for your model
```python
MY_MODEL_TRANSFORMS = transforms.Compose([...])
```
Finally, if it is a generation model add to GEN_MODELS. If the model is a patch encoder add it PATCH_MODELS. In case it's a slide model add it to SLIDE_MODELS. If the your implemented model can also process text add to also to REPORT_MODELS.

### Define model load
At ```src/models/models.py``` in ```load_model```
```python
def load_model(model_name: str, device: str)
    ...
    elif model_name == "your_model":
        # Your code goes here
        # Ensure vision_encoder, img_transforms, text_encoder and tokenizer are loaded
        # Leave vision encoder or text_encoder to None if your model doesn't process image or text
    ...
```

### Define forward
At ```src/models/forwards.py```y define all forwards for image, text and tokenize
```python
@torch.no_grad
@torch.inference_mode
def get_my_model_patch_embeddings(vision_encoder, patch: Tensor, device: str, **kwargs) -> np.ndarray:
    # Your code here
    return patch_embeddings.cpu().numpy()

@torch.no_grad
@torch.inference_mode
def get_my_model_slide_embeddings(vision_encoder, patch: Tensor, device: str, **kwargs) -> np.ndarray:
    # Your code here
    return slide_embeddings.cpu().numpy()

@torch.no_grad
@torch.inference_mode
def get_my_model_text_embeddings(text_encoder, **kwargs) -> np.ndarray:
    # Your code here
    return text_embeddings.cpu().numpy()

@torch.no_grad
@torch.inference_mode
def my_model_tokenize(text: str, tokenizer, device: str) -> dict[str, torch.Tensor]:
    # Your code here
```

### Launch model in pipeline
At ```src/pipeline/mp_pipeline.py```
```python
def get_function_references(model_name: str) -> Tuple[Callable, Callable, Callable]:
    elif model_name == "my_model"
        # img_embedding_function = model_forwards.get_my_model_patch_embeddings
        # img_embedding_function = model_forwards.get_my_model_slide_embeddings
        tokenizing_function = model_forwards.my_model_tokenize
        report_embedding_function = model_forwards.get_my_model_text_embeddings
```

If your model only process patches your target functions is ```process_patch_only_model```.
If the model processes patches and text then use ```process_patch_text_model```.
If you are implementing and patch-slide model that also processes text then the target functions becomes ```process_patch_slide_text_model```.
```python
def begin():
    for i in range(len(self.models_to_use)):
        elif model == "my_model":
            p = torch_mp.Process(
                target=self.process_patch_slide_text_model, # Change this according to your model
                args=(
                    self.devices[i],
                    model,
                    self.sender_queues_dict[model],
                    self.receive_queues_dict[model],
                ),
                kwargs=self.model_kwargs,
            )
```
