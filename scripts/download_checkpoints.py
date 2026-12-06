"""Download released models or training initialization weights into checkpoints/."""

import argparse
import shutil

from huggingface_hub import hf_hub_download

from c3pdar import CHECKPOINTS, REPOSITORY

RELEASE_REVISION = "756327b526644089bd7d6f98c22d39fa2785539e"
RELEASES = {
    "c3pdar_resnet50": "c3pdar_resnet50.pth",
    "c3pdar_dv3": "c3pdar_cdino.pth",
    "c3pdar_dit": "c3pdar_dit.pth",
}
UPSTREAM = {
    "radargen": ("TomerBo/RadarGen_600M_512px_TS", "9e69a088f23a1b9fbc822c2ab32393543d2dccb0",
                 ["RadarGen_600M_512px_TS.safetensors"]),
    "dcae": ("mit-han-lab/dc-ae-f32c32-sana-1.1", "64547fd6e83db7bec338319d05ac9fe26d449ec2",
             ["config.json", "model.safetensors"]),
    "sana": ("Efficient-Large-Model/Sana_600M_512px", "74fe47d31d67e318ffbc0d7b81200d667001e2b5",
             ["checkpoints/Sana_600M_512px_MultiLing.pth"]),
    "dinov3": ("timm/vit_small_patch16_dinov3.lvd1689m", "3bf4720a82ec2066db88137180ff1f83a675cef0",
               ["model.safetensors"]),
}


def download(name):
    if name == "resnet50":
        from torch.hub import load_state_dict_from_url
        from torchvision.models import ResNet50_Weights

        directory = CHECKPOINTS / "resnet50"
        load_state_dict_from_url(ResNet50_Weights.IMAGENET1K_V2.url, model_dir=directory,
                                 map_location="cpu", check_hash=True)
        print(directory / "resnet50-11ad3fa6.pth", flush=True)
        return
    if name in RELEASES:
        repository, revision, files = "LorenzHuber/C3P-dar", RELEASE_REVISION, [RELEASES[name]]
    else:
        repository, revision, files = UPSTREAM[name]
    directory = CHECKPOINTS / repository.split("/")[1]
    for filename in files:
        path = hf_hub_download(repository, filename, revision=revision, local_dir=directory)
        print(path, flush=True)
    if name in RELEASES:
        config = directory / RELEASES[name].replace(".pth", ".yaml")
        shutil.copyfile(REPOSITORY / "configs/inference" / f"{name}.yaml", config)
        print(config, flush=True)
    if name in ("c3pdar_dit", "radargen"):
        download("dcae")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("models", nargs="+", choices=[*RELEASES, *UPSTREAM, "resnet50"])
    args = parser.parse_args()
    for name in args.models:
        download(name)


if __name__ == "__main__":
    main()
