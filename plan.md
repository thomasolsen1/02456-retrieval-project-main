# Implementering i Python: DPR-projektet

Nov 2, 2026 · @Thomas Olsen

## Repoet: hvad der skal udfyldes

Starter-repoet `02456-retrieval-project-main` har tomme funktioner i 7 filer. De er markeret med `raise NotImplementedError()` eller `# TODO`. Byg dem i tabellernes rækkefølge. `python main.py` kører TF-IDF på FiQA, så den kan testes, så snart tf\_idf.py er færdig. "Afsnit" henviser til projektbeskrivelsen, "Del" til afsnittene længere nede i denne guide.

### 1. src/retrievers/tf\_idf.py (klassen TFIDF)

| Funktion | Hvad den skal gøre | Information | Eksempel |
| --- | --- | --- | --- |
| `PreprocessText(text)` | Lav en tekst om til en liste af ord: små bogstaver, fjern uønskede tegn, del op | Del 2 | [GfG: Text Preprocessing in Python](https://www.geeksforgeeks.org/machine-learning/text-preprocessing-in-python-set-1/) (lowercase, fjern tegnsætning, tokenisering) |
| `GetQueryVocabulary(query)` | Alle forskellige ord i en søgning | Del 2 | [Stack Abuse: TF-IDF from scratch](https://stackabuse.com/python-for-nlp-creating-tf-idf-model-from-scratch/) (opbygning af ordforråd) |
| `GetDocumentVocabulary(document)` | Alle forskellige ord i et dokument (`document.GetText()`) | Del 2 | [Stack Abuse: TF-IDF from scratch](https://stackabuse.com/python-for-nlp-creating-tf-idf-model-from-scratch/) |
| `GetDocumentFrequencies()` | Ordbog {ord: antal dokumenter, ordet står i}. Det er n\_qi i formlen | Afsnit 2.1, del 3–5 | [Stack Abuse: TF-IDF from scratch](https://stackabuse.com/python-for-nlp-creating-tf-idf-model-from-scratch/) (`doc_containing_word`) |
| `GetInverseDocumentFrequencies()` | Ordbog {ord: IDF} med IDF = log(N / n\_qi) | Afsnit 2.1, del 3–5 | [Stack Abuse: TF-IDF from scratch](https://stackabuse.com/python-for-nlp-creating-tf-idf-model-from-scratch/) (`word_idf_values`) · [GfG: Understanding TF-IDF](https://www.geeksforgeeks.org/machine-learning/understanding-tf-idf-term-frequency-inverse-document-frequency/) (regneeksempel) |
| `GetDocumentTermCounts(document)` | Ordbog {ord: antal gange i dokumentet}. Det er f\_ij | Afsnit 2.1, del 3–5 | [GfG: Find Frequency of Each Word](https://www.geeksforgeeks.org/python/find-frequency-of-each-word-in-a-string-in-python/) (`collections.Counter`) |
| `GetDocumentsTFIDFVectors()`, ved `# TODO` | Fyld matricen: række = dokument, kolonne = ord (`self.term_to_index`), værdi = TF · IDF. TF = f\_ij divideret med det hyppigste ords antal i dokumentet | Afsnit 2.1 | [GfG: Create a Sparse Matrix with SciPy](https://www.geeksforgeeks.org/python/how-to-create-a-sparse-matrix-in-python/) (sæt værdier i `lil_matrix`) · [Stack Abuse: TF-IDF from scratch](https://stackabuse.com/python-for-nlp-creating-tf-idf-model-from-scratch/) |
| `QueryToVector(queries)`, ved `# TODO` | For hver søgning: tæl hvert ord, og sæt antallet i den rigtige kolonne. Ord, der ikke findes i corpus, springes over | Docstring i funktionen | [GfG: Find Frequency of Each Word](https://www.geeksforgeeks.org/python/find-frequency-of-each-word-in-a-string-in-python/) · [GfG: Create a Sparse Matrix with SciPy](https://www.geeksforgeeks.org/python/how-to-create-a-sparse-matrix-in-python/) |

`GetCorpusVocabulary` og `CalculateScores` er allerede skrevet.

### 2. src/retrievers/bm25.py (klassen BM25, arver fra TFIDF)

| Funktion | Hvad den skal gøre | Information | Eksempel |
| --- | --- | --- | --- |
| Ny metode ved `# TODO: Add methods for computing self.bm25_matrix` | Byg `self.bm25_matrix` som TF-IDF-matricen, men med BM25's TF-formel (bruger κ = `self.k1`, b = `self.b` og `GetDocumentLengths()`, som allerede findes) | Afsnit 2.1, del 3–5 | [ethen8181: BM25 intro](https://nbviewer.org/format/script/github/ethen8181/machine-learning/blob/master/search/bm25_intro.ipynb) (BM25 fra bunden med k1, b og gennemsnitslængde) · [GfG: What is BM25](https://www.geeksforgeeks.org/nlp/what-is-bm25-best-matching-25-algorithm/) |
| `GetInverseDocumentFrequencies()` (ny, overskriver TFIDF's) | BM25's IDF: log((N + 1) / (n\_qi + 0,5)) | Afsnit 2.1 | [ethen8181: BM25 intro](https://nbviewer.org/format/script/github/ethen8181/machine-learning/blob/master/search/bm25_intro.ipynb) (`idf_`; brug projektbeskrivelsens formel) · [GfG: Method Overriding in Python](https://www.geeksforgeeks.org/python/method-overriding-in-python/) |
| `__init__` | Kald jeres nye metode efter linjen `self.b = b`. Lav også `self.term_to_index`, som ellers kun laves for TF-IDF | Se næste afsnit om fejl | [GfG: Python super() with \_\_init\_\_()](https://www.geeksforgeeks.org/python/python-super-with-__init__-method/) |

### 3. src/evaluation/metrics.py

| Funktion | Hvad den skal gøre | Information | Eksempel |
| --- | --- | --- | --- |
| `calculatePrecision` (ny) | Antal rigtige i top-k divideret med k. Input er listen af True/False fra `retrieveQueryAndGetRelevancies` | Del 6 | [Evidently AI: Ranking metrics](https://docs.evidentlyai.com/reference/all-metrics/ranking-metrics) (Precision@K) |
| `calculateMRR` (ny) | 1 / plads for første True, 0 hvis ingen | Del 6 | [Spot Intelligence: Mean Reciprocal Rank](https://spotintelligence.com/2024/08/02/mean-reciprocal-rank-mrr/) (regneeksempel og `calculate_mrr` i Python) |
| `Evaluate` | Tilføj precision og MRR til `scores`, beregnet som gennemsnit over søgningerne, ligesom recall | Del 6 | `calculateRecall` og `Evaluate` i samme fil viser mønstret |

`calculateRecall` findes allerede. Den dividerer med min(k, antal relevante), ikke med antal relevante som standard-Recall@k. Beslut, hvilken I bruger, og skriv det i rapporten.

### 4. src/retrievers/models/encoder.py (klassen TransformerEncoder)

| Funktion | Hvad den skal gøre | Information | Eksempel |
| --- | --- | --- | --- |
| `setup_model()` | Byg lagene: embedding (token-id → vektor, `nn.Embedding`), positionsrepræsentation og `n_layers` encoder-blokke med multi-head attention (`n_heads`), residual + layer norm og feed-forward (`feed_forward_dim`). Størrelserne står i `config/model/encoder.yaml` | Afsnit 2.2 og 5, del 7–10 | [GfG: Working of Encoders in Transformers](https://www.geeksforgeeks.org/deep-learning/working-of-encoders-in-transformers/) (hel encoder-blok i PyTorch) · [GfG: Multi-Head Attention](https://geeksforgeeks.org/multi-head-attention-mechanism) · [GfG: Positional Encoding](https://www.geeksforgeeks.org/nlp/positional-encoding-in-transformers/) · [GfG: Word Embedding in PyTorch](https://www.geeksforgeeks.org/deep-learning/word-embedding-in-pytorch/) |
| `pool(x)` | Tre varianter: `cls` (vektor på plads 0), `max` (største værdi pr. dimension) og `mean` (gennemsnit). Max og mean skal ignorere padding | Læringsmål, del 11 | [Hugging Face: all-MiniLM-L6-v2](https://huggingface.co/mmine/all-MiniLM-L6-v2) (funktionen `mean_pooling` med `attention_mask`; max laves på samme måde med `max` i stedet for gennemsnit) · [Zilliz: mean pooling](https://zilliz.com/ai-faq/why-is-mean-pooling-often-used-on-the-token-outputs-of-a-transformer-like-bert-to-produce-a-sentence-embedding) |
| `forward(x)` | Token-id'er → embeddings + positioner → blokkene → pool → én vektor pr. tekst | Del 7–11 | [GfG: Create Model using Custom Module in PyTorch](https://www.geeksforgeeks.org/machine-learning/create-model-using-custom-module-in-pytorch/) (`__init__` + `forward`) · [GfG: Working of Encoders in Transformers](https://www.geeksforgeeks.org/deep-learning/working-of-encoders-in-transformers/) |

Repoet har ingen tokenizer, men `transformers` er i requirements.txt. En færdig tokenizer (`AutoTokenizer.from_pretrained(...)`) laver tekst om til token-id'er og en `attention_mask` ([GfG: AutoModel and Auto Classes](https://www.geeksforgeeks.org/artificial-intelligence/automodel-and-auto-classes-in-hugging-face/)).

### 5. src/training/loss.py (klassen DPRLoss)

| Funktion | Hvad den skal gøre | Information | Eksempel |
| --- | --- | --- | --- |
| `forward(queries, documents)` | Begge er B × dim. Regn B × B-tabellen af prikprodukter og tag cross-entropy med diagonalen som rigtigt svar | Afsnit 2.2, del 12–14 | [GfG: Softmax and Cross-Entropy in PyTorch](https://www.geeksforgeeks.org/python/how-to-implement-softmax-and-cross-entropy-in-python-and-pytorch/) (`nn.CrossEntropyLoss`) · [GfG: Contrastive Learning with SimCLR](https://www.geeksforgeeks.org/deep-learning/contrastive-learning-with-simclr-in-pytorch/) (similarity-matrix med `torch.matmul`) · [Simplified Guide: Multiple Negatives Ranking Loss](https://www.simplified.guide/sentence-transformers/loss-multiple-negatives-ranking-train) (in-batch negatives forklaret) |

### 6. src/training/trainer.py (klassen Trainer)

| Funktion | Hvad den skal gøre | Information | Eksempel |
| --- | --- | --- | --- |
| `train(query_encoder, document_encoder)` | Træningsløkken: lav batches af (søgning, rigtigt dokument) fra `corpus.train`, tokenisér, encod med hver sin encoder, beregn `self.criterion`, `backward`, optimizer-skridt. Gem vægtene med `torch.save(encoder.state_dict(), sti)` | Del 12–14 | [GfG: Train a Deep Learning Model With PyTorch](https://www.geeksforgeeks.org/deep-learning/train-a-deep-learning-model-with-pytorch/) (epoker, batches, `zero_grad`/`backward`/`step`) · [GfG: PyTorch DataLoader](https://www.geeksforgeeks.org/deep-learning/pytorch-dataloader/) (egen `Dataset`-klasse og batches) · [GfG: Save and Load Models in PyTorch](https://www.geeksforgeeks.org/deep-learning/save-and-load-models-in-pytorch/) |

### 7. src/retrievers/dpr.py (klassen DPR)

| Funktion | Hvad den skal gøre | Information | Eksempel |
| --- | --- | --- | --- |
| `__load_models()` | Udfyld `TransformerEncoder(...)` med værdier fra `self.cfg.model`, og gem de to encodere på `self` | config/model/encoder.yaml | [GfG: Save and Load Models in PyTorch](https://www.geeksforgeeks.org/deep-learning/save-and-load-models-in-pytorch/) (`load_state_dict(torch.load(...))`) |
| Ny: byg vektordatabasen | Encod alle dokumenter med dokument-encoderen én gang, og gem vektorerne | Del 15 | [GfG: What is Dense Passage Retrieval](https://www.geeksforgeeks.org/nlp/what-is-dense-passage-retrieval-dpr/) (FAISS med `IndexFlatIP`) · [GfG: What is FAISS](https://www.geeksforgeeks.org/data-science/what-is-faiss/) (`index.add` og `index.search`) |
| Ny: `CalculateScores(queries)` | Encod søgningerne og regn prikprodukt mod alle dokumentvektorer → matrice (søgninger × dokumenter). Lader I DPR arve fra `Retriever` ligesom TFIDF, virker `Lookup` og `retrieveQueryAndGetRelevancies` uden ændringer | Del 15–16 | [GfG: Matrix multiplication using PyTorch](https://www.geeksforgeeks.org/python/python-matrix-multiplication-using-pytorch/) · [GfG: Top k elements of a tensor](https://www.geeksforgeeks.org/python/how-to-find-the-k-th-and-the-top-k-elements-of-a-tensor-in-pytorch/) (`torch.topk`) · [GfG: Python super() with \_\_init\_\_()](https://www.geeksforgeeks.org/python/python-super-with-__init__-method/) (arv) |

### 8. Findes ikke i repoet

| Hvad | Information | Eksempel |
| --- | --- | --- |
| Valg af metode i `main.py`: koden laver altid TF-IDF. Brug `cfg.retriever.method` til at vælge TF-IDF, BM25 eller DPR, og kald træningen for DPR | config/retriever/\*.yaml | [Hydra: Selecting default configs](https://hydra.cc/docs/1.3/tutorials/basic/your_first_app/defaults/) (config-grupper og `defaults`) |
| Attention maps: lad jeres attention-lag gemme vægtene, så de kan tegnes | Projektmål 6, del 18 | [GfG: Seaborn Heatmap](https://www.geeksforgeeks.org/python/seaborn-heatmap-a-comprehensive-guide/) (heatmap med ord på akserne via `xticklabels`) · [BertViz](https://pypi.org/project/bertviz) |

**Ekstra kilder til repo-delene:** [GeeksforGeeks: Word Embedding in PyTorch](https://www.geeksforgeeks.org/deep-learning/word-embedding-in-pytorch/) (`nn.Embedding`) · [GeeksforGeeks: Working of Encoders in Transformers](https://www.geeksforgeeks.org/deep-learning/working-of-encoders-in-transformers/) (en hel encoder-blok i PyTorch) · [GeeksforGeeks: AutoModel and Auto Classes](https://www.geeksforgeeks.org/artificial-intelligence/automodel-and-auto-classes-in-hugging-face/) (`AutoTokenizer`) · [GeeksforGeeks: Train a Deep Learning Model With PyTorch](https://www.geeksforgeeks.org/deep-learning/train-a-deep-learning-model-with-pytorch/) (træningsløkke) · [GeeksforGeeks: Save and Load Models in PyTorch](https://www.geeksforgeeks.org/deep-learning/save-and-load-models-in-pytorch/) (`state_dict`) · [FiQA-datasættet, som repoet bruger](https://huggingface.co/datasets/vibrantlabsai/fiqa)

## Fejl i starter-koden

Disse fejl fandt jeg ved at læse koden igennem. Ingen af dem er TODO'er, men de stopper programmet eller giver forkerte tal, når I kommer til den del.

| Fil, linje | Problem | Rettelse |
| --- | --- | --- |
| data\_utils/download\_retrieval\_datasets.py, 2–3 | `HF_HUB_OFFLINE=1` og `HF_DATASETS_OFFLINE=1` forhindrer, at datasættene hentes første gang | Udkommentér de to linjer til første kørsel |
| data\_utils/corpus.py, 83–87 | Koden forventer, at `text` er en liste af dokumenter, og det gælder for FiQA (`ground_truths`). For SQuAD er `context` én tekststreng, så løkken kører over de enkelte bogstaver og laver et dokument-id pr. bogstav | Gør SQuAD's `context` til en liste med ét element, før id'erne laves. Bemærk også, at flere SQuAD-spørgsmål deler samme afsnit, som så får flere id'er |
| main.py, 26–31 | Laver test-søgninger fra `corpus.test`, men SQuAD har kun train og validation, så `corpus.test` er `None` | Spring test over, når den ikke findes, eller del validation op |
| main.py | Bruger altid TF-IDF og ignorerer `cfg.retriever` | Se punkt 8 ovenfor |
| config/retriever/tf\_idf.yaml | `method: "td-idf"` er stavet forkert | Ret til `tf-idf`, eller brug den stavemåde konsekvent |
| config/fiqa\_experiment.yaml | `model: encoder` mangler under `defaults`, så `cfg.model` findes ikke, når DPR skal bruge den | Tilføj `- model: encoder` ([Hydra: defaults](https://hydra.cc/docs/1.3/tutorials/basic/your_first_app/defaults/)) |
| retrievers/bm25.py | `self.term_to_index` laves kun i `GetDocumentsTFIDFVectors`, som kun køres for TF-IDF. `QueryToVector` fejler derfor for BM25 | Lav `term_to_index` i BM25's egen matrix-metode |
| retrievers/models/encoder.py, 7 | `__init__` kalder ikke `super().__init__()`, så PyTorch melder fejl, når der tildeles lag | Tilføj `super().__init__()` som første linje ([GfG: Custom Module in PyTorch](https://www.geeksforgeeks.org/machine-learning/create-model-using-custom-module-in-pytorch/)) |
| retrievers/models/encoder.py, 27 | `pool` bruger `self.cfg`, som klassen ikke har, og får ingen `attention_mask` til at ignorere padding | Giv `pooling_type` med i `__init__`, og send masken med til `pool` |
| retrievers/dpr.py, 9–10 | Kommentaren angiver argumenterne i en anden rækkefølge end `TransformerEncoder` har dem | Brug navngivne argumenter, fx `n_layers=...` |
| retrievers/dpr.py, 15 og 19 | `load_state_dict` får en filsti, men skal have de indlæste vægte | `load_state_dict(torch.load(sti))` ([GfG: Save and Load Models](https://www.geeksforgeeks.org/deep-learning/save-and-load-models-in-pytorch/)) |
| retrievers/dpr.py, 18 | Tjekker `query_encoder_weights_path` i stedet for `document_encoder_weights_path` | Ret nøglen |
| training/trainer.py, 9 | `train` mangler `self` som første argument | `def train(self, query_encoder, document_encoder)` |

`Lookup` i base\_retriever.py sorterer alle dokumenter i almindelig Python for hver søgning. På FiQA's 5.500 trænings-søgninger kan det tage lang tid. Evaluer på validation og test, før I kører train.

## Overblik

Der skal bygges 18 dele i Python, i rækkefølgen nedenfor. Hver del bygger på de foregående. Projektbeskrivelsen anbefaler selv [The Illustrated Transformer](https://jalammar.github.io/illustrated-transformer/) og [The Annotated Transformer](https://aclanthology.org/W18-2509/) som baggrund, og [DPR-artiklen](https://aclanthology.org/2020.emnlp-main.550/) er grundlaget for del 12–16.

**Data og klassisk søgning**

1. Indlæs FiQA og SQuAD
2. Del tekst op i ord (tokenisering)
3. TF-IDF-score
4. BM25-score
5. Rangering: sorter dokumenterne efter score for hver søgning
6. Metrikker: Precision@k, Recall@k og MRR

**Transformer-encoder**

7. Attention og multi-head attention
8. Positionsrepræsentation
9. Layer normalization og residual connections
10. Saml det til en encoder-blok
11. Pooling: fra mange ord-vektorer til én vektor

**Dense Passage Retrieval**

12. To encodere: én til passager (f\_θ) og én til søgninger (g\_ϕ)
13. Den kontrastive loss fra projektbeskrivelsens afsnit 2.2
14. Træningsløkken
15. Vektordatabase: gem alle passagers vektorer
16. Dense retrieval: find de nærmeste passager til en søgning

**Sammenligning og analyse**

17. Kør TF-IDF, BM25 og DPR gennem de samme metrikker
18. Attention maps

## Del 1–2: Data

**Hvad det er.** Et søgedatasæt består af tre lister. Et *corpus* er bunken af tekster, man søger i, ligesom alle bøgerne på et bibliotek. *Queries* er de spørgsmål, folk stiller. *Relevansannoteringer* (ofte kaldet qrels) er facitlisten: for hvert spørgsmål står der, hvilke tekster der er det rigtige svar.

**De to datasæt.** FiQA er finansielle spørgsmål med svar fra et forum. Repoet bruger versionen vibrantlabsai/fiqa (link i repo-afsnittet), hvor hvert spørgsmål har en liste af rigtige svar (`ground_truths`). Alle svarene tilsammen er corpus, og der er 5.500 train-, 500 validation- og 648 test-spørgsmål. SQuAD er spørgsmål til afsnit fra Wikipedia. Hvert spørgsmål hører til ét afsnit (`context`), og det afsnit er facit ([SQuAD på Hugging Face](https://huggingface.co/datasets/rajpurkar/squad/viewer/plain_text/train?p=2)).

**Sådan gør I**

1. Hent begge datasæt med Hugging Face-biblioteket `datasets` og funktionen `load_dataset` ([GeeksforGeeks: Using HuggingFace datasets](https://www.geeksforgeeks.org/nlp/accessing-huggingface-datasets-for-nlp-experiments/)). Repoets Corpus-klasse i src/data\_utils/corpus.py gør det allerede.
2. Corpus-klassen laver også tre opslagsværker for hvert datasæt: tekst-id → tekst, spørgsmåls-id → spørgsmål og spørgsmåls-id → relevante tekst-id'er.
3. SQuAD har ikke et færdigt corpus, og Corpus-klassen håndterer det forkert (se fejltabellen). Ret det, så alle forskellige `context`-afsnit bliver dokumenter med hvert sit id.
4. Tokenisering (del 2): skriv PreprocessText i tf\_idf.py, der laver en tekst om til en liste af ord. Det simpleste er små bogstaver og opdeling ved mellemrum og tegnsætning. Brug den samme funktion på både tekster og spørgsmål.

## Del 3–5: TF-IDF, BM25 og rangering

**Hvad det er.** Begge metoder giver hver tekst point for, hvor godt dens ord matcher søgningens ord. To ting tæller. Hvis et søgeord står mange gange i teksten, giver det flere point (TF, term frequency). Sjældne ord tæller mere end almindelige (IDF, inverse document frequency). Et match på "dividend" siger meget, et match på "the" næsten intet.

BM25 er en forbedret TF-IDF med to justeringer. For det første giver ordet tyvende gang næsten ingen ekstra point, så gentagelser ikke kan snyde (det styrer κ). For det andet bliver lange tekster ikke favoriseret, bare fordi de har flere ord (det styrer b).

**Sådan gør I**

1. Gå én gang igennem hele corpus og tæl tre ting: hvor mange gange hvert ord står i hver tekst, hvor mange tekster hvert ord står i, og hvor lang hver tekst er.
2. TF-IDF (del 3): brug formlerne i projektbeskrivelsens afsnit 2.1. For hver søgning lægges TF-IDF for hvert søgeord sammen til én score pr. tekst.
3. BM25 (del 4): samme fremgangsmåde, men med BM25-formlerne for TF og IDF fra afsnit 2.1. Vælg værdier for κ og b, og skriv dem i rapporten.
4. Rangering (del 5): sorter teksterne efter score, højeste først, og gem de øverste k tekst-id'er for hver søgning.
5. Kontrollér på et lille håndlavet eksempel med 3 tekster, at tallene passer med det, I regner på papir.

Projektmålet siger "from scratch", så brug ikke scikit-learns `TfidfVectorizer` til selve løsningen. Den bruger desuden en anden udgave af formlen end projektbeskrivelsen.

**Kilder:** [GeeksforGeeks: Understanding TF-IDF](https://www.geeksforgeeks.org/machine-learning/understanding-tf-idf-term-frequency-inverse-document-frequency/) (forklaring og regneeksempel) · [GeeksforGeeks: What is BM25](https://www.geeksforgeeks.org/nlp/what-is-bm25-best-matching-25-algorithm/) (formlen og hvad k1 og b gør; k1 er det, projektbeskrivelsen kalder κ)

## Del 6: Precision@k, Recall@k og MRR

**Hvad det er.** Metrikkerne giver karakter til en søgemaskine ved at sammenligne dens top-k-liste med facitlisten. Forestil jer, at søgemaskinen viser 10 resultater, og at 3 af dem er rigtige:

- **Precision@10** = 3 / 10 = 0,3: hvor stor en del af det viste der er rigtigt.
- **Recall@10**: hvor stor en del af alle de rigtige svar der kom med. Findes der 4 rigtige svar i alt, er den 3 / 4 = 0,75.
- **MRR** (Mean Reciprocal Rank): hvor højt oppe det første rigtige svar ligger. På plads 1 giver det 1, på plads 2 giver det ½, på plads 3 giver det ⅓, osv. Findes intet rigtigt svar, giver det 0.

Alle tre beregnes for hver søgning og bagefter som gennemsnit over alle søgninger.

**Sådan gør I**

1. Skriv én funktion pr. metrik. Den får den rangerede liste fra del 5, facitlisten og k.
2. Skriv én samlet funktion, der kører alle tre metrikker over alle søgninger og returnerer gennemsnittene. Den samme funktion skal bruges til TF-IDF, BM25 og DPR, så tallene kan sammenlignes.
3. Test funktionerne på et eksempel, I har regnet i hånden, som det ovenfor.

**Kilde:** [Evidently AI: Ranking metrics](https://docs.evidentlyai.com/reference/all-metrics/ranking-metrics) (definitioner og formler for alle tre; siden taler om "brugere", hvor I har søgninger)

## Del 7–10: Transformer-encoderen

**Hvad det er.** En encoder læser en tekst og laver hvert ord om til en liste af tal (en vektor), der beskriver ordet *i sin sammenhæng*. "Bank" får forskellige tal i "river bank" og "bank account". Det sker i fire byggeklodser.

**Attention (del 7).** Hvert ord "kigger rundt" på de andre ord i sætningen og beslutter, hvor meget det skal låne fra hver af dem. Det svarer til et møde, hvor hver deltager lytter mest til dem, der siger noget relevant for ham. Teknisk får hvert ord tre vektorer: en query ("hvad leder jeg efter?"), en key ("hvad kan jeg tilbyde?") og en value ("det her er mit indhold"). Ligner en query og en key hinanden meget, lånes der meget af den tilhørende value. *Multi-head* attention betyder, at det gøres flere gange parallelt, så hvert "hoved" kan holde øje med noget forskelligt.

**Positionsrepræsentation (del 8).** Attention ved ikke i sig selv, hvilken rækkefølge ordene står i. "Hund bider mand" og "mand bider hund" ville se ens ud. Derfor lægges et "pladsnummer" i form af en vektor til hvert ord, før attention kører.

**Layer normalization og residual connections (del 9).** Layer normalization skalerer tallene for hvert ord, så de hverken bliver for store eller for små. En residual connection lægger lagets input oven i dets output. Laget skal så kun lære en *rettelse* til det, der allerede er der, i stedet for at bygge alt op fra bunden. Det gør dybe netværk lettere at træne.

**Encoder-blokken (del 10).** Saml det i rækkefølgen: attention → residual + layer normalization → et lille feed-forward-netværk pr. ord → residual + layer normalization. En hel encoder er flere sådanne blokke stablet oven på hinanden.

**Sådan gør I**

1. Implementér hver byggeklods som sin egen PyTorch-klasse (`nn.Module`), og test dem hver for sig med små tilfældige input: kommer der det rigtige antal tal ud?
2. I attention skal udfyldningsord (padding) ignoreres. Giv dem en meget lav score, før der regnes vægte ud.
3. Saml klodserne til en encoder-blok.
4. Repoet er sat op til, at jeres egen encoder (encoder.py, størrelser i config/model/encoder.yaml) bruges i DPR. Projektbeskrivelsen nævner også en prætrænet BERT eller ModernBERT som mulighed (afsnit 3).

**Kilder:** [GeeksforGeeks: Multi-Head Attention Mechanism](https://geeksforgeeks.org/multi-head-attention-mechanism) (med PyTorch-kode) · [GeeksforGeeks: Positional Encoding in Transformers](https://www.geeksforgeeks.org/nlp/positional-encoding-in-transformers/) · [GeeksforGeeks: What is Layer Normalization?](https://www.geeksforgeeks.org/deep-learning/what-is-layer-normalization/) (med PyTorch-kode) · [GeeksforGeeks: Introduction to Residual Networks](https://www.geeksforgeeks.org/machine-learning/introduction-to-residual-networks/) · [GeeksforGeeks: Architecture and Working of Transformers](https://www.geeksforgeeks.org/deep-learning/architecture-and-working-of-transformers-in-deep-learning/) (hvordan klodserne sættes sammen) · [The Illustrated Transformer](https://jalammar.github.io/illustrated-transformer/) (anbefalet i projektbeskrivelsen)

## Del 11: Pooling

**Hvad det er.** Encoderen giver én vektor pr. ord, men til søgning skal hele teksten være én vektor. Pooling er måden, man koger dem ned på. De to mest almindelige måder:

- **CLS-pooling:** BERT sætter et særligt ord, \[CLS\], foran hver tekst. Man bruger blot dets vektor som repræsentant for hele teksten, lidt som at lade ordstyreren opsummere mødet.
- **Mean pooling:** man tager gennemsnittet af alle ordenes vektorer, ligesom et gennemsnit af alle deltagernes meninger.

**Sådan gør I**

1. CLS: tag vektoren på plads 0 i encoderens output.
2. Mean: tag gennemsnittet over ordene, men kun de rigtige ord. Udfyldningsord (padding) skal tælles fra, ellers trækker de gennemsnittet. Tokenizerens `attention_mask` (1 for rigtige ord, 0 for padding) viser, hvilke ord der tæller.
3. Læringsmålet er at forstå forskellige pooling-mekanismer, så lav begge og skriv i rapporten, hvilken I bruger og hvorfor.

**Kilder:** [Zilliz: Why is mean pooling often used](https://zilliz.com/ai-faq/why-is-mean-pooling-often-used-on-the-token-outputs-of-a-transformer-like-bert-to-produce-a-sentence-embedding) (mean vs. CLS) · [Hugging Face Forum: Generating sentence embeddings](https://discuss.huggingface.co/t/generating-sentence-embeddings-from-pretrained-transformers-model/3314) (CLS- og mean-strategien fra Sentence-BERT). Ingen af de to forklarer padding-delen; den står i punkt 2.

## Del 12–14: DPR-træning

**Hvad det er.** I DPR laves både spørgsmål og passager om til vektorer, og en passage er relevant, hvis dens vektor "peger samme vej" som spørgsmålets. Det måles med prikproduktet: jo højere tal, jo bedre match. Træningen lærer encoderne at sætte rigtige par tæt sammen og forkerte par langt fra hinanden. Det kaldes kontrastiv læring.

**Loss'en uden formler.** Tag en batch med B spørgsmål og deres B rigtige passager. For hvert spørgsmål er det som en multiple choice-opgave med B svarmuligheder. Spørgsmålets egen passage er det rigtige svar, og de andre spørgsmåls passager er forkerte svar ("in-batch negatives"). Loss'en er lav, når modellen giver det rigtige svar meget højere score end de forkerte. Det er præcis formlen i projektbeskrivelsens afsnit 2.2.

**Sådan gør I**

1. To encodere (del 12): f\_θ til passager og g\_ϕ til spørgsmål. I repoet er begge jeres egen TransformerEncoder med pooling fra del 11 (dpr.py).
2. Træningsdata: lav par af (spørgsmål, rigtig passage) ud fra facitlisten fra del 1.
3. Loss (del 13): encod en batch spørgsmål og en batch passager, og regn alle prikprodukter ud på én gang. Det giver en B × B-tabel, hvor diagonalen er de rigtige par. Formlen i afsnit 2.2 er det samme som almindelig cross-entropy på hver række i tabellen, med "svar nr. i" som det rigtige for række i. PyTorch har den indbygget som `nn.CrossEntropyLoss`.
4. Træningsløkken (del 14): for hver batch beregnes loss, `loss.backward()` og et optimizer-skridt. Hold øje med, at loss falder.
5. I kører på CPU, så hold modellen lille (repoets standard er 6 lag og 128 dimensioner) og teksterne korte, og start med få træningspar for at se, hvor lang tid det tager.

**Kilder:** [GeeksforGeeks: What is Dense Passage Retrieval (DPR)?](https://www.geeksforgeeks.org/nlp/what-is-dense-passage-retrieval-dpr/) (de to encodere, prikprodukt, in-batch negatives) · [GeeksforGeeks: Contrastive Learning in NLP](https://www.geeksforgeeks.org/nlp/contrastive-learning-in-nlp/) · [GeeksforGeeks: Softmax and Cross-Entropy in Python and PyTorch](https://www.geeksforgeeks.org/python/how-to-implement-softmax-and-cross-entropy-in-python-and-pytorch/) (med `nn.CrossEntropyLoss`) · [Karpukhin et al. 2020, DPR-artiklen](https://aclanthology.org/2020.emnlp-main.550/)

## Del 15–17: Vektordatabase, dense retrieval og sammenligning

**Hvad det er.** Når encoderne er trænet, laves alle passager om til vektorer én gang og gemmes. Det er vektordatabasen. Et nyt spørgsmål laves om til en vektor, og databasen finder de passager, hvis vektorer passer bedst (højeste prikprodukt). Det er som at slå op i et kartotek, der er sorteret efter betydning i stedet for alfabet.

**Sådan gør I**

1. Vektordatabase (del 15): kør alle passager gennem f\_θ i små portioner, og gem vektorerne i én stor tabel sammen med deres tekst-id'er. Gem den på disk, så det kun skal gøres én gang pr. model.
2. Dense retrieval (del 16): kør spørgsmålet gennem g\_ϕ, regn prikproduktet med alle passage-vektorer, og tag de k højeste. Det kan gøres direkte i PyTorch med en matrixmultiplikation og `torch.topk`, eller med biblioteket FAISS. Brug i så fald et inner product-indeks (`IndexFlatIP`), da loss'en bruger prikprodukt.
3. Sammenligning (del 17): send DPR's top-k-lister gennem den samme metrik-funktion fra del 6 som TF-IDF og BM25, på de samme test-spørgsmål, og saml alle tal i én tabel.

**Kilder:** [GeeksforGeeks: What is FAISS?](https://www.geeksforgeeks.org/data-science/what-is-faiss/) (tilføj vektorer og søg; siden bruger `IndexFlatL2`, I skal bruge `IndexFlatIP`) · [GeeksforGeeks: What is Dense Passage Retrieval (DPR)?](https://www.geeksforgeeks.org/nlp/what-is-dense-passage-retrieval-dpr/) (eksempel med `IndexFlatIP`; kodekommentaren siger fejlagtigt L2-afstand)

## Del 18: Attention maps

**Hvad det er.** En attention map er et billede af, hvem der lytter til hvem i attention-trinnet fra del 7. Ordene står langs begge akser, og farven viser, hvor meget ord A låner fra ord B. Projektmålet er at bruge dem til at undersøge, hvordan information flyttes mellem ordene.

**Sådan gør I**

1. Få attention-vægtene ud af modellen. I jeres egen attention-klasse kan I gemme dem. I en Hugging Face-model fås de ved at kalde modellen med `output_attentions=True`.
2. Vælg nogle få sætninger eller spørgsmål-passage-par, og tegn vægtene for ét lag og ét hoved som et heatmap (fx med matplotlib), med ordene på akserne.
3. Alternativt kan biblioteket BertViz vise dem interaktivt i en Jupyter-notebook. Det har tre visninger: ét hoved ad gangen, alle lag og hoveder på én gang og en neuron-visning.
4. Beskriv kvalitativt, hvad I ser: hvilke ord kigger på hvilke, og ændrer mønsteret sig fra de første til de sidste lag?

**Kilder:** [BertViz på PyPI](https://pypi.org/project/bertviz) (installation og eksempler, virker med Hugging Face-modeller) · [The Illustrated Transformer](https://jalammar.github.io/illustrated-transformer/) (viser attention som billede)
