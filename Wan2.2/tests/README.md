
Put all your models (Wan2.2-T2V-A14B, Wan2.2-I2V-A14B, Wan2.2-TI2V-5B) in a folder and specify the max GPU number you want to use.

```bash
bash ./tests/test.sh <local model dir> <gpu number>
```

CPU comparison against an official Wan2.2 checkout (requires torch, numpy, and
Diffusers; does not load model checkpoints):

```bash
python tests/test_upstream_alignment.py --upstream /path/to/official/Wan2.2 -v
```

See [the alignment audit](../UPSTREAM_ALIGNMENT.md) for scope and limitations.
