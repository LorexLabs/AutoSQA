# Label tables

| File | What it is | Origin and licence |
|---|---|---|
| `audioset_leaves.csv` | `label_id, label, category`: the 208 AudioSet ontology nodes that label the example noise pool | Ids and names from the AudioSet Ontology (Gemmeke et al., ICASSP 2017; https://github.com/audioset/ontology; CC BY-SA 4.0). Credit the ontology when you publish data labelled with it. |
| `audioset_label_map.csv` | ESC-50 / UrbanSound8K native class name -> AudioSet node | Written for this project (MIT, like the code); the node names it quotes come from the AudioSet Ontology (see above). |

The ontology file itself is not shipped: `autosqa datagen noise fetch` downloads it (pinned commit, checked SHA-256).
