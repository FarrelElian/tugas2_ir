# Tugas 2 — Retrieval Data dan Mesin Pencari Sederhana

> **Hasil eksekusi sudah tersimpan** di `hasil/run_log.txt` (seluruh output terminal), beserta CSV dan grafik
> di `hasil/`. langsung dapat membaca hasil tanpa menjalankan ulang; untuk mereproduksi, jalankan `python main.py`.
> **Laporan Tugas 2** ada di `laporan/LaporanTugas2.docx`
> Jika dataset atau label diubah, jalankan ulang agar log ikut diperbarui.

## Struktur folder
```
tugas2_ir/
├── data/         dataset_crawling_ir.csv (hasil Tugas 1), dataset_preprocessed.csv (dibuat otomatis)
├── index/        inverted_index.json, inverted_index.csv
├── src/
│   ├── config.py             semua parameter dan lokasi berkas
│   ├── preprocessing.py      pembersihan data, case folding, tokenisasi, stopword, stemming
│   ├── indexing.py           inverted index (term -> {doc_id: tf})
│   ├── boolean_retrieval.py  AND / OR / NOT / tanda kurung
│   ├── tfidf_retrieval.py    TF-IDF, vektor, cosine similarity
│   ├── bm25.py               BM25 (k1 = 1,2; b = 0,75)
│   ├── search_engine.py      alur query -> Top-k, cuplikan, CLI terminal
│   ├── qrels.py              query uji, pooling, label relevansi
│   ├── evaluation.py         P@k, R@k, F1@k, MAP, MRR, nDCG, bootstrap
│   ├── experiments.py        Eksperimen 1-3, analisis BM25, sensitivitas, ablasi
│   └── sanity_tests.py       uji kebenaran implementasi
├── evaluation/   queries.csv, qrels_template_v2.csv, qrels_labeled_v2.csv, qrels_final.csv
├── hasil/        run_log.txt, hasil_ranking_topk.csv, metrik_*.csv, grafik *.png
├── main.py       menjalankan seluruh pipeline dan MENCETAK setiap hasil
├── app.py        antarmuka web (Streamlit)
└── requirements.txt
```

### Instalasi dan menjalankan
```bash
python -m pip install -r requirements.txt
python main.py
streamlit run app.py


## Cara menjalankan
| Tujuan | Perintah |
|---|---|
| Seluruh pipeline + evaluasi + log | `python main.py` |
| Antarmuka web | `streamlit run app.py` |
| Mesin pencari di terminal | `python -m src.search_engine` (tambah `--demo` untuk contoh tanpa input) |
| Demo satu modul | `python -m src.preprocessing`, `python -m src.indexing`, `python -m src.boolean_retrieval`, `python -m src.tfidf_retrieval`, `python -m src.bm25`, `python -m src.sanity_tests` |

## Contoh query
| Query | Metode |
|---|---|
| `harga beras naik` | bm25 / tfidf |
| `operasi pasar minyak goreng` | bm25 / tfidf |
| `bulog AND stok AND beras` | boolean |
| `cabai AND (turun OR anjlok)` | boolean |
| `kucing terbang` | contoh "dokumen tidak ditemukan" |

## Alur data (query sampai Top-k)
1. Query pengguna diproses dengan pipeline yang sama seperti dokumen (case folding, cleaning, stopword, stemming).
2. Postings tiap term query diambil dari inverted index sehingga hanya dokumen kandidat yang dihitung.
3. Skor dihitung: cosine pada bobot TF-IDF, atau BM25, atau himpunan Boolean.
4. Dokumen diurutkan menurut skor menurun.
5. Top-k ditampilkan: nomor peringkat, judul, URL, skor, dan cuplikan kalimat yang paling cocok dengan query.

## Keterbatasan
- `naik` dikecualikan dari stopword (ada di daftar Sastrawi) karena merupakan sinyal arah harga.
- Angka dibuang saat preprocessing, sehingga query berbasis angka tidak didukung.
- Dengan ±10 query, selisih TF-IDF vs BM25 perlu dibaca bersama interval bootstrap pada log bagian 12.
- Recall dihitung terhadap dokumen relevan yang ada di pool; dokumen tak berlabel dianggap tidak relevan.

# Tugas 3 – Word Embedding dan Modern Information Retrieval


```bash
pip install -r requirements.txt
streamlit run app_tugas3.py
```

## Penambahan Word2Vec (CBOW dan Skip-gram)

Menambahkan dua retriever semantic tambahan:
- `word2vec_cbow`: CBOW memprediksi kata target dari konteks sekitarnya.
- `word2vec_skipgram`: Skip-gram memprediksi konteks dari kata target.

Model dilatih secara lokal dari `docs_tokens` (hasil preprocessing dataset project).
Representasi query dan dokumen menggunakan **IDF-weighted mean embedding**, lalu
diurutkan dengan **Cosine Similarity**. 

### Parameter
Atur di `src/config.py`:
- `W2V_VECTOR_SIZE`: dimensi vektor (default 100).
- `W2V_WINDOW`: lebar konteks (default 5).
- `W2V_MIN_COUNT`: frekuensi minimum kata (default 1).
- `W2V_EPOCHS`: jumlah epoch (default 30).
- `W2V_WORKERS`: jumlah worker (default 1 untuk membantu reproduksibilitas).
- `W2V_SEED`: seed random (default 42).

<<<<<<< HEAD
<<<<<<< HEAD
## Penambahan Deep Learning (`deep_sbert` / Sentence-BERT)

Menambahkan retriever semantik berbasis Sentence-BERT (`DeepTextRetriever`) serta penanganan aman saat dependensi PyTorch/Sentence-BERT tidak tersedia di environment lokal:
- `src/deep_text_retrieval.py`: implementasi `DeepTextRetriever` dengan cache vektor dokumen (`.npy`) dan penjagaan `ImportError` / `OSError` saat memuat `sentence_transformers` / `torch`.
- `src/search_engine.py`: integrasi `deep_sbert` dengan *fallback* aman sehingga metode lain tetap dapat berjalan ketika `DeepTextRetriever` gagal diinisialisasi.
- `src/experiments.py`: penambahan pengecekan `_has_deep_sbert`, penyesuaian `experiment1` dan `export_topk`, serta fungsi `experiment_deep_sbert` untuk menghitung `AP`, `MAP`, `nDCG@10`, dan Top-$k$ saat `deep_sbert` aktif.
=======
>>>>>>> eea81ae795262765c864d3528e2b820cc032265e
=======
>>>>>>> eea81ae795262765c864d3528e2b820cc032265e
```





