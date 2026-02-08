# 此项目是对 LLM+project+CLIP 进行对齐训练

llm 模型通过能力评估，最终选择Qwen3-14B

CLIP 模型选择的是clip-vit-base-patch32

projector 的映射维度为 64 到 llm

build_llava_jsonl.py 重建 llava 到 coco2017 图片的索引

build_mixed_jsonl.py 混合 coco 和 vqa 的数据，为了进行 stage2 训练

build_mixed_300k_433.py 混合比例进行对模型的 clip last 1 layer, project, lora in llm 微调。vqa:coco:llava比例4:3:3.

infer_vlm_stage1.py 推理模型在 stage1 训练之后的模型参数（测试，只额外加上projector 微调的参数）

infer_vlm_stage2.py 推理模型在 stage2 训练之后的模型参数（测试，加上 projector 和 clip last 1 layer 微调的参数）

infer_vqa_with_lora.py 对模型在 stage3 训练完成之后的评估测试，soft accuracy 可以达到 63%

train_stage1_vit_qwen3_align_sft.py stage1训练代码

train_stage2_mixed_vqa_caption.py stage2 训练代码

train_stage3_mixed_lora.py stage3 训练代码

