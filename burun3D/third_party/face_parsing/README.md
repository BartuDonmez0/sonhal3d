# Face parsing sources

`bisenet.py` and `resnet.py` are vendored without modification from [FaceXlib](https://github.com/xinntao/facexlib/tree/master/facexlib/parsing). The upstream code license is preserved in `LICENSE`.

The 19-class model is obtained from the [official FaceXlib v0.2.0 release](https://github.com/xinntao/facexlib/releases/tag/v0.2.0), using `parsing_bisenet.pth`. The model remains separate from this source directory in `assets/mediapipe` and is fetched by `tools/download_models.py`.

Downloaded model SHA-256: `468e13ca13a9b43cc0881a9f99083a430e9c0a38abd935431d1c28ee94b26567`.

The project wrapper crops each input to the projected face and ear bounds before inference, and restores labels to the original image coordinates. Original uploads are preserved. Ear pixels are restricted to ear mesh sampling, with local registration around the attachment. Eye and nose sampling are protected from this registration. Any completion of occluded surfaces is recorded in the generated model metadata.
