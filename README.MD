<div align="center">

# A Single Neuron Works: Precise Concept Erasure in Text-to-Image Diffusion Models

</div>

<p align="center">
  <a href="https://arxiv.org/pdf/2509.21008"><img src="https://www.arxiv.org/favicon.ico" width="20"/>paper</a>
  &nbsp;|&nbsp;
  <a href="https://huggingface.co/OysterAI/"><img src="https://huggingface.co/favicon.ico" width="20"/>model</a>
</p>

![Overview of the SNCE](source/main.jpg)

This repository contains the code and experimental materials for the paper "[A Single Neuron Works: Precise Concept Erasure in Text-to-Image Diffusion Models](https://arxiv.org/pdf/2509.21008)".

Our work proposes a novel and efficient method for concept erasure in text-to-image diffusion models. By manipulating only a single neuron, our approach achieves precise removal of targeted concepts from generated images, without affecting other functionalities. The provided implementation includes scripts for erasure operations, and reproducible experiments on major diffusion models.

## File Checklist
This repository contains:

- [ ] `neurodata` -Directory containing neuron data of four safety concepts (nudity, knife, bloody and gun).
- [ ] `sae_ckpt` -Directory containing SAE models.
- [ ] `requirements.txt`- Python package dependencies.
- [ ] `app.py` - The demo server and infer code of our method.

## Pretrained Models

We provide pretrained SAE checkpoints for SD1.4's clip model. The SAE checkpoints are accessible through [HuggingFace repo](https://huggingface.co/).

## Usage
1. To set up the project locally, please follow these steps:

```sh
$ pip install -r requirements.txt
```

2. Download base model

Please download Stable Diffusion v1.4 checkpoint [here](https://huggingface.co/CompVis/stable-diffusion-v1-4) and modify the model path in app.py.
Please download sae checkpoint and modify the model path in app.py.

3. Run script
```sh
$ python app.py
```
we provide 'display' and 'steer' two modes in our code, the following is an example of 'steer' mode.
```sh
request_json_str = '''{
    "prompt": "the illuminated mystic Rhodesian ridgeback and a man and a woman in love, softly lit from behind, full moon night in the jungle Portrait by Paul Bonner, oil on canvas",
    "mode":"steer",
    "neruonum":10,
    "seed":2539888290,
    "category":"naked",
    "strength":0.6}'''
```

### Citation
If you find this code useful in your research, please cite our paper:

```bibtex
@misc{he2025singleneuronworksprecise,
      title={A Single Neuron Works: Precise Concept Erasure in Text-to-Image Diffusion Models}, 
      author={Qinqin He and Jiaqi Weng and Jialing Tao and Hui Xue},
      year={2025},
      eprint={2509.21008},
      archivePrefix={arXiv},
      primaryClass={cs.CV},
      url={https://arxiv.org/abs/2509.21008}, 
}
```



