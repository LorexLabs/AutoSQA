"""Import every built-in implementation so that its ``@register`` decorator runs.

The registries in :mod:`autosqa.core.registry` are empty tables; an implementation
becomes reachable under its bare name only once the module that defines it has
been imported. Built-ins are gathered here, in one place, so that user code and
the command line can populate every registry with a single import::

    import autosqa.builtins  # noqa: F401

There is one import line per built-in module (dimension kinds, formatters and
parsers, labelers, distortions, placements, noise and corpus sources, selection
rules, LLM backends). Modules with heavy optional dependencies keep those
imports inside the implementation so that ``import autosqa.builtins`` stays
cheap. Importing a built-in module here
is the *only* sanctioned way to register it, so that ``autosqa.core.registry``
itself never imports a feature module.

Plugins outside the package are loaded with :func:`autosqa.core.registry.load_plugins`
(``autosqa --plugins ...``), never from here.
"""

from __future__ import annotations

# Clean corpora: the three corpus sources.
import autosqa.datagen.corpus.sources.librispeech  # noqa: F401
import autosqa.datagen.corpus.sources.local_dir  # noqa: F401
import autosqa.datagen.corpus.sources.mls_hf  # noqa: F401

# Descriptions: the vllm, transformers and openai_compat LLM backends (model libraries are imported lazily in setup()).
import autosqa.datagen.describe.backends  # noqa: F401

# Injection: the eight built-in distortions and the trim_to_content placement (DSP libraries are imported lazily).
import autosqa.datagen.distortion.distortions  # noqa: F401
import autosqa.datagen.distortion.placements  # noqa: F401

# Clean-corpus filtering: the built-in selection rules.
import autosqa.datagen.filtering.rules  # noqa: F401

# Labelers: DistillMOS, DNSMOS, NISQA / NISQA-TTS, STOI and the generic Hugging Face audio classifier
# (their model packages are imported lazily inside setup()).
import autosqa.datagen.labeling.labelers.distillmos  # noqa: F401
import autosqa.datagen.labeling.labelers.dnsmos  # noqa: F401
import autosqa.datagen.labeling.labelers.hf_audio_classifier  # noqa: F401
import autosqa.datagen.labeling.labelers.nisqa  # noqa: F401
import autosqa.datagen.labeling.labelers.stoi  # noqa: F401

# Noise pool: the csv_dir source, the split / sampler / label-space built-ins and the AudioSet example sources.
import autosqa.datagen.noise_prep.audioset.label_spaces  # noqa: F401
import autosqa.datagen.noise_prep.audioset.sources  # noqa: F401
import autosqa.datagen.noise_prep.label_spaces  # noqa: F401
import autosqa.datagen.noise_prep.samplers  # noqa: F401
import autosqa.datagen.noise_prep.sources  # noqa: F401
import autosqa.datagen.noise_prep.splits  # noqa: F401

# Dimension kinds, target formatters and the frame event parser.
import autosqa.dimensions.events  # noqa: F401
import autosqa.dimensions.formatters  # noqa: F401
import autosqa.dimensions.kinds  # noqa: F401
import autosqa.dimensions.views  # noqa: F401  (the two views of a dimensions file, see autosqa.core.rundir.FileView)

__all__: list[str] = []
