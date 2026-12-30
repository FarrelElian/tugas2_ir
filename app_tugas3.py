"""Dashboard Tugas 3 yang membaca artefak hasil notebook Kaggle."""
from pathlib import Path
import json, re, os
import numpy as np
import pandas as pd
import streamlit as st
import joblib
from scipy.sparse import load_npz
from sklearn.metrics.pairwise import cosine_similarity
from rank_bm25 import BM25Okapi
from sentence_transformers import SentenceTransformer
from Sastrawi.Stemmer.StemmerFactory import StemmerFactory
from Sastrawi.StopWordRemover.StopWordRemoverFactory import StopWordRemoverFactory

st.set_page_config(page_title='Modern Information Retrieval - Tugas 3', page_icon='🔎', layout='wide')
DEFAULT_ARTIFACTS = Path(os.getenv('TUGAS3_ARTIFACT_DIR', Path(__file__).parent/'C:\tugas2_ir'))

@st.cache_resource(show_spinner='Memuat artefak eksperimen...')
def load_artifacts(path_text):
    root=Path(path_text)
    cfg=json.loads((root/'dashboard_config.json').read_text(encoding='utf-8'))
    docs=pd.read_csv(root/'dataset/dataset_preprocessed.csv').fillna('')
    docs['doc_id']=docs.doc_id.astype(str)
    tokens=[str(x).split() for x in docs.tokens]
    ids=docs.doc_id.tolist()
    vectorizer=joblib.load(root/'models/tfidf/vectorizer.joblib')
    matrix=load_npz(root/'models/tfidf/document_matrix.npz')
    bm25_data=joblib.load(root/'models/bm25/bm25_index.joblib')
    bm25=BM25Okapi(bm25_data['corpus_tokens'],k1=bm25_data['k1'],b=bm25_data['b'])
    embeddings=np.load(root/'embeddings/document_embeddings.npy')
    model=SentenceTransformer(str(root/'models/sentence_transformer/model'))
    metrics=pd.read_csv(root/'evaluation/metrics_summary.csv')
    return cfg,docs,ids,vectorizer,matrix,bm25,embeddings,model,metrics

def make_preprocessor():
    stemmer=StemmerFactory().create_stemmer()
    stops=(set(StopWordRemoverFactory().get_stop_words()) | {'detik','detikcom','detikfinance','com','rp','ribu','juta','kg','kilogram','per','kata','ujar','tutur','jelas','menurut','mengatakan','dikutip'})-{'naik'}
    cache={}
    def process(text):
        text=str(text).lower(); text=re.sub(r'https?://\S+|www\.\S+',' ',text); text=re.sub(r'\d+',' ',text); text=re.sub(r'[^a-z\s]',' ',text)
        toks=[t for t in re.sub(r'\s+',' ',text).strip().split() if len(t)>=2 and t not in stops]
        out=[]
        for t in toks:
            if t not in cache: cache[t]=stemmer.stem(t)
            if len(cache[t])>=2 and cache[t] not in stops: out.append(cache[t])
        return out
    return process

st.title('🔎 Modern Information Retrieval – Berita Harga Pangan')
st.caption('Dashboard membaca model, preprocessing, embedding, index, dan evaluasi yang disimpan dari Kaggle.')
path=st.sidebar.text_input('Folder artefak',str(DEFAULT_ARTIFACTS))
if not (Path(path)/'dashboard_config.json').exists():
    st.warning('Artefak belum ditemukan. Ekstrak tugas3_artifacts.zip ke folder proyek atau masukkan lokasi folder artefak pada sidebar.')
    st.stop()
try:
    cfg,docs,ids,vectorizer,matrix,bm25,embeddings,model,metrics=load_artifacts(path)
except Exception as exc:
    st.error(f'Gagal memuat artefak: {exc}'); st.stop()
preprocess=make_preprocessor()
with st.sidebar:
    st.header('Pengaturan pencarian')
    method_label=st.selectbox('Metode',['Sentence-BERT (Semantic)','BM25','TF-IDF + Cosine','Hybrid RRF'])
    top_k=st.slider('Jumlah hasil',1,20,5)
    st.caption(f"Korpus: {len(docs)} dokumen | Model: {cfg.get('methods')}")
query=st.text_input('Masukkan query',placeholder='Contoh: harga beras mengalami kenaikan')
if st.button('Cari',type='primary') and query.strip():
    qt=preprocess(query)
    if not qt: st.warning('Query tidak menghasilkan token setelah preprocessing.')
    else:
        if method_label=='TF-IDF + Cosine':
            qv=vectorizer.transform([' '.join(qt)]); scores=cosine_similarity(qv,matrix).ravel(); order=np.argsort(-scores); ranked=[(ids[i],float(scores[i])) for i in order]
        elif method_label=='BM25':
            scores=bm25.get_scores(qt); order=np.argsort(-scores); ranked=[(ids[i],float(scores[i])) for i in order]
        elif method_label=='Sentence-BERT (Semantic)':
            qv=model.encode([query.strip()],convert_to_numpy=True,normalize_embeddings=True)[0]; scores=embeddings@qv; order=np.argsort(-scores); ranked=[(ids[i],float(scores[i])) for i in order]
        else:
            bscore=bm25.get_scores(qt); b_order=np.argsort(-bscore); qv=model.encode([query.strip()],convert_to_numpy=True,normalize_embeddings=True)[0]; sscore=embeddings@qv; s_order=np.argsort(-sscore)
            fused={}
            for order in [b_order,s_order]:
                for rank,idx in enumerate(order,1): fused[idx]=fused.get(idx,0)+1/(60+rank)
            ranked=[(ids[i],float(v)) for i,v in sorted(fused.items(),key=lambda x:-x[1])]
        st.subheader(f'{method_label} — Top {top_k}')
        for rank,(did,score) in enumerate(ranked[:top_k],1):
            row=docs.loc[docs.doc_id==did].iloc[0]
            st.markdown(f"**{rank}. [{row['title']}]({row['url']})**")
            st.caption(f'Dokumen: {did} | Skor: {score:.6f}')
            content=str(row.get('content',''))
            st.write(content[:450]+('...' if len(content)>450 else ''))
            st.divider()

st.subheader('Ringkasan evaluasi eksperimen Kaggle')
st.dataframe(metrics.round(4),use_container_width=True,hide_index=True)
fig_path=Path(path)/'figures/comparison_metrics.png'
if fig_path.exists(): st.image(str(fig_path),caption='Perbandingan metrik retrieval')
st.info('Skor dashboard untuk query baru merupakan skor retrieval, bukan metrik evaluasi. Metrik di atas berasal dari query dan qrels eksperimen yang disimpan.')
