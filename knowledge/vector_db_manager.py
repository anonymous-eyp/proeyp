"""Physical index for facts. All application reads go through SelectivePolicyView."""
import json
from pathlib import Path
from utils.config_loader import Settings
from utils.utils import stable_company_id
import hashlib

def sha(value):
    payload = value if isinstance(value, bytes) else json.dumps(value, sort_keys=True, ensure_ascii=False).encode('utf-8')
    return hashlib.sha256(payload).hexdigest()

class VectorDBManager:
    def __init__(self, persist_directory=None, embedding_function=None, settings=None):
        self.settings = settings or Settings.from_env()
        self.persist_directory = str(persist_directory or self.settings.vector_db_dir)
        self._embeddings = embedding_function

    @property
    def embeddings(self):
        if self._embeddings is None:
            from langchain_huggingface import HuggingFaceEmbeddings
            kwargs = {'device': self.settings.embedding_device}
            if not Path(self.settings.embedding_model).exists():
                kwargs['revision'] = self.settings.embedding_revision
            self._embeddings = HuggingFaceEmbeddings(
                model_name=self.settings.embedding_model, model_kwargs=kwargs,
                encode_kwargs={'normalize_embeddings': True},
            )
        return self._embeddings

    def collection(self, company):
        from langchain_chroma import Chroma
        return Chroma(collection_name=stable_company_id(company), persist_directory=self.persist_directory,
                      embedding_function=self.embeddings)

    def index_facts(self, company, facts):
        """Stable-ID writes; keeps source evidence for inactive as well as active facts."""
        from langchain_core.documents import Document
        from langchain_text_splitters import RecursiveCharacterTextSplitter
        splitter = RecursiveCharacterTextSplitter(chunk_size=self.settings.chunk_size,
                                                  chunk_overlap=self.settings.chunk_overlap)
        documents, ids = [], []
        for fact in facts:
            if fact['company'] != company:
                raise ValueError('Cross-company index write rejected')
            text = fact['statement'] + '\n证据原文：\n' + fact['evidence_text']
            metadata = {'fact_id': fact['fact_id'], 'source_id': fact['source_id'],
                        'source': fact['source_metadata']['source'], 'publish_date': fact['published_at'],
                        'effective_from': fact.get('effective_from') or '', 'subject': fact['subject'],
                        'predicate': fact['predicate'], 'slot': fact['slot'],
                        'scope': json.dumps(fact['qualifiers'], ensure_ascii=False, sort_keys=True),
                        'cardinality': fact['cardinality'], 'explicit_update': fact['explicit_update'],
                        'extraction_fallback': fact['extraction_fallback']}
            for i, doc in enumerate(splitter.split_documents([Document(page_content=text, metadata=metadata)])):
                chunk_id = sha([fact['fact_id'], i, doc.page_content])[:32]
                doc.metadata['chunk_id'] = chunk_id
                documents.append(doc)
                ids.append(chunk_id)
        if documents:
            db = self.collection(company)
            for i in range(0, len(documents), 128):
                db.add_documents(documents[i:i+128], ids=ids[i:i+128])
        return len(documents)
