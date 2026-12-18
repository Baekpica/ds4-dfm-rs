# NemoChonk tokenizer references

`chat.json` and `text.json` hold token ids from mistral-common 2.0.0rc1
(`MistralTokenizer.from_file`, InstructTokenizerV15) over `tekken.json` of
`mistralai/NemoChonk-Flash-422B-A24B-Preview` at revision
`418b84aa0a1f4c912fe220f544f515a44b259389`. `text` is the decode that keeps
control tokens. `images` lists the pixel width and height of each image part.
The first eight chat cases are the release's own goldens.

`image.json` samples the OpenCV INTER_AREA resize and the image encoder of
the same mistral-common version. `bars.png` is the reference image and
`alpha.png` tests compositing over white. The Pixtral gate checks the
logits after all 12 image rows and their separators.
