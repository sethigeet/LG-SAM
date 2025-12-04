# ruff: noqa: E702

from PIL import Image

from models.earthmind import EarthMind
from models.falcon import Falcon
from models.qwen3_vl_8b import Qwen3VL8B
from models.remotesam import RemoteSAM
from models.sam3 import SAM3Segmenter
from pipelines.earthmind import EarthMindPipeline
from pipelines.falcon import FalconPipeline
from pipelines.majority_voting import MajorityVotingPipeline
from pipelines.qwen_remotesam_sam3 import QwenRemoteSAMSAM3Pipeline
from pipelines.remotesam import RemoteSAMPipeline
from pipelines.remotesam_sam3 import RemoteSAMSAM3Pipeline
from pipelines.remotesam_sam3_v2 import RemoteSAMSAM3V2Pipeline
from pipelines.sam3 import SAM3Pipeline

# fmt: off
# TODO: Send the models to different devices
# Models
earthmind = EarthMind(); earthmind.load()
earthmind_ft = EarthMind(load_finetuned=True); earthmind_ft.load()
falcon = Falcon(); falcon.load()
sam3 = SAM3Segmenter(); sam3.load()
remotesam = RemoteSAM(); remotesam.load()
qwen3_vl_8b = Qwen3VL8B(); qwen3_vl_8b.load()

# Pipelines
earthmind_pipeline = EarthMindPipeline(); earthmind_pipeline.model = earthmind
falcon_pipeline = FalconPipeline(); falcon_pipeline.model = falcon
sam3_pipeline = SAM3Pipeline(); sam3_pipeline.model = sam3
remotesam_pipeline = RemoteSAMPipeline(); remotesam_pipeline.model = remotesam
remotesam_sam3_pipeline = RemoteSAMSAM3Pipeline(); remotesam_sam3_pipeline.detector = remotesam; remotesam_sam3_pipeline.sam3 = sam3
remotesam_sam3_v2_pipeline = RemoteSAMSAM3V2Pipeline(); remotesam_sam3_v2_pipeline.qwen = qwen3_vl_8b; remotesam_sam3_v2_pipeline.detector = remotesam; remotesam_sam3_v2_pipeline.sam3 = sam3
qwen_remotesam_sam3_pipeline = QwenRemoteSAMSAM3Pipeline(); qwen_remotesam_sam3_pipeline.qwen3vl = qwen3_vl_8b; qwen_remotesam_sam3_pipeline.sam3 = sam3; qwen_remotesam_sam3_pipeline.remotesam = remotesam

pipeline = MajorityVotingPipeline(
    pipelines=[
        earthmind_pipeline,
        falcon_pipeline,
        sam3_pipeline,
        remotesam_pipeline,
        remotesam_sam3_pipeline,
        remotesam_sam3_v2_pipeline,
        qwen_remotesam_sam3_pipeline,
    ],
)
pipeline.load_models()
# fmt: on


def generate_caption(image: Image.Image) -> str:
    # NOTE: Don't add <image> tag here, it is automatically added by `earthmind.answer`
    return earthmind.answer(image, "Describe this image in 50 words.")


def answer_boolean_question(image: Image.Image, question: str) -> bool:
    # NOTE: Don't add <image> tag here, it is automatically added by `earthmind.answer`
    answer = earthmind_ft.answer(image, f"Answer with only 'Yes' or 'No': {question}")
    if (
        "true" in answer.lower()
        or "false" in answer.lower()
        or "yes" in answer.lower()
        or "no" in answer.lower()
    ):
        return "true" in answer.lower() or "yes" in answer.lower()
    else:
        print(f"Warning: Model generated a non-boolean answer for {question}: {answer}")
        return False


def answer_numerical_question(image: Image.Image, question: str) -> int:
    # NOTE: Don't add <image> tag here, it is automatically added by `earthmind.answer`
    answer = earthmind_ft.answer(image, f"Numeric question: {question}")
    answer = answer.strip().split("\n")[-1].strip()
    if answer.isnumeric():
        return int(answer)
    else:
        print(f"Warning: Model generated a non-numeric answer for {question}: {answer}")
        return 1


def answer_text_question(image: Image.Image, question: str) -> str:
    # NOTE: Don't add <image> tag here, it is automatically added by `earthmind.answer`
    return earthmind_ft.answer(image, f"Give straight-forward answer: {question}")


def generate_bboxes(image: Image.Image, question: str) -> list[list[float]]:
    # NOTE: Don't add <image> tag here, it is automatically added by `remotesam.generate`
    w, h = image.size
    return [
        [
            bbox["oriented_bbox"][0] / w,
            bbox["oriented_bbox"][1] / h,
            bbox["oriented_bbox"][2] / w,
            bbox["oriented_bbox"][3] / h,
            bbox["oriented_bbox"][4] / w,
            bbox["oriented_bbox"][5] / h,
            bbox["oriented_bbox"][6] / w,
            bbox["oriented_bbox"][7] / h,
        ]
        for bbox in pipeline.process_image(image, question)
    ]
