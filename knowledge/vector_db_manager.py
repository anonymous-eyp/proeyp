import os
import sys
import json
from typing import List, Optional
from pathlib import Path

sys.path.append(str(Path(__file__).parent.parent))

from langchain_chroma import Chroma
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.document_loaders import TextLoader
from langchain_core.documents import Document
from chromadb import PersistentClient

from utils.config_loader import load_config
from utils.utils import company_name_to_company_id

EMBEDDING_DEVICE = "gpu"
LOCAL_MODEL_CACHE = ""
CHUNK_SIZE = 256
CHUNK_OVERLAP = 30

cfg = load_config()
VECTOR_DB_DIRECTORY = cfg["system"]["vector_db_dir"]


class VectorDBManager:
    def __init__(self, persist_directory: str = VECTOR_DB_DIRECTORY):
        self.persist_directory = persist_directory
        self.vector_db = None
        self.embeddings = HuggingFaceEmbeddings(
            model_name=LOCAL_MODEL_CACHE,
            model_kwargs={"device": EMBEDDING_DEVICE},
            encode_kwargs={"normalize_embeddings": True},
        )

    def _load_single_document(self, file_path: str) -> List:
        if not os.path.exists(file_path):
            raise FileNotFoundError(f"File not found: {file_path}")
        loader = TextLoader(file_path, encoding="utf-8")
        return loader.load()

    def _split_documents(
        self,
        documents: List[Document],
        chunk_size: int = CHUNK_SIZE,
        chunk_overlap: int = CHUNK_OVERLAP,
    ) -> List:
        text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=chunk_size, chunk_overlap=chunk_overlap
        )
        return text_splitter.split_documents(documents)

    def create_or_update_vector_db_by_company_name(
        self, company_name: str, file_paths: List[str], overwrite: bool = True
    ) -> Chroma:
        all_documents = []
        for file_path in file_paths:
            docs = self._load_single_document(file_path)
            split_docs = self._split_documents(docs)
            all_documents.extend(split_docs)
            print(
                f"Processed file: {file_path}, generated {len(split_docs)} document chunks"
            )

        collection_name = company_name_to_company_id(company_name)

        if overwrite or not os.path.exists(self.persist_directory):
            self.vector_db = Chroma.from_documents(
                documents=all_documents,
                embedding=self.embeddings,
                persist_directory=self.persist_directory,
                collection_name=collection_name,
            )
            print(f"Created new vector database at: {self.persist_directory}")
        else:
            self.vector_db = Chroma(
                persist_directory=self.persist_directory,
                embedding_function=self.embeddings,
                collection_name=collection_name,
            )
            self.vector_db.add_documents(all_documents)
            print(
                f"Appended documents to existing database, total count: {self.vector_db._collection.count()}"
            )
        return self.vector_db

    def get_company_news_by_company_name(
        self, company_name: str, file_news_paths_root="./news_data"
    ):
        file_news_paths = f"{file_news_paths_root}/{company_name}_news.json"
        try:
            with open(file_news_paths, "r", encoding="utf-8") as f:
                news_list = json.load(f)
        except FileNotFoundError:
            print(f"Error: File not found {file_news_paths}")
            return None
        except json.JSONDecodeError:
            print(f"Error: {file_news_paths} is not a valid JSON file")
            return None

        for idx, news in enumerate(news_list, start=1):
            print(f"\n=== News Item {idx} ===")
            content = news.get("content", "No content field")
            print(content.strip())

    def get_company_init_knowledge_path_by_company_name(
        self, company_name: str, file_company_init_knowledge_paths_root="./data"
    ):
        file_company_init_knowledge_paths = (
            f"{file_company_init_knowledge_paths_root}/{company_name}"
        )

        if not os.path.isdir(file_company_init_knowledge_paths):
            print(f"Error: '{file_company_init_knowledge_paths}' is not a valid directory")
            return None
        else:
            target_files_list = []
            for filename in os.listdir(file_company_init_knowledge_paths):
                file_path = os.path.join(
                    file_company_init_knowledge_paths, filename
                )
                target_files_list.append(file_path)
            return target_files_list

    def load_existing_db(self, company_name: str) -> Optional[Chroma]:
        collection_name = company_name_to_company_id(company_name)
        if os.path.exists(self.persist_directory):
            self.vector_db = Chroma(
                persist_directory=self.persist_directory,
                embedding_function=self.embeddings,
                collection_name=collection_name,
            )
            print(
                f"Loaded vector database for {company_name}, document count: {self.vector_db._collection.count()}"
            )
            return self.vector_db
        print("No existing vector database found")
        return None

    def check_all_collections(self):
        client = PersistentClient(path=self.persist_directory)
        collections = client.list_collections()
        print("All collection names:")
        for coll in collections:
            print(f"- {coll.name}")

    def check_all_docs_num_by_company_name(self, company_name: str):
        client = PersistentClient(path=self.persist_directory)
        collection_name = company_name_to_company_id(company_name)
        try:
            collection = client.get_collection(name=collection_name)
            doc_count = collection.count()
            print(
                f"Document count in collection '{collection_name}' ({company_name}): {doc_count}"
            )
            return doc_count
        except ValueError:
            print(f"Collection '{collection_name}' ({company_name}) does not exist")
            return 0


def init_all_company_knowledge_to_chroma(
    all_company_info_path="./company_info.json",
):
    try:
        with open(all_company_info_path, "r", encoding="utf-8") as f:
            company_info = json.load(f)
    except FileNotFoundError:
        print(f"Error: Company info file not found {all_company_info_path}")
        return
    except json.JSONDecodeError:
        print(f"Error: Invalid JSON format in {all_company_info_path}")
        return

    for company_name, _ in company_info.items():
        print(f"\nProcessing company: {company_name}")
        db_manager = VectorDBManager()
        target_files_list = db_manager.get_company_init_knowledge_path_by_company_name(
            company_name
        )
        if target_files_list:
            db_manager.create_or_update_vector_db_by_company_name(
                company_name=company_name,
                file_paths=target_files_list,
                overwrite=True,
            )
            db_manager.check_all_collections()
            db_manager.check_all_docs_num_by_company_name(company_name)


def add_company_news_to_chroma_by_company_name(
    company_name: str, file_news_paths_root="./news_data"
):
    print(f"\nAdding news for company: {company_name}")
    db_manager = VectorDBManager()
    file_news_paths = f"{file_news_paths_root}/{company_name}_news.json"

    print(f"News file path: {file_news_paths}")

    news_documents = []
    try:
        with open(file_news_paths, "r", encoding="utf-8") as f:
            news_list = json.load(f)
    except FileNotFoundError:
        print(f"Error: News file not found {file_news_paths}")
        return
    except json.JSONDecodeError:
        print(f"Error: {file_news_paths} is not a valid JSON file")
        return

    for idx, news in enumerate(news_list):
        news_content = news.get("content", "").strip()
        if not news_content:
            print(f"Skipping empty news item {idx + 1}")
            continue

        news_metadata = {
            "source": file_news_paths,
            "news_index": idx,
            "title": news.get("title", "No title"),
            "media": news.get("media", "Unknown media"),
            "publish_date": news.get("publish_date", "Unknown date"),
            "link": news.get("link", "No link"),
            "refer": news.get("refer", "No reference"),
            "file_type": "json_news",
        }

        news_doc = Document(
            page_content=news_content,
            metadata=news_metadata,
        )
        news_documents.append(news_doc)
        print(
            f"Extracted news item {idx + 1}, length: {len(news_content)} characters"
        )

    if not news_documents:
        print("No valid news content extracted")
        return

    split_news_docs = db_manager._split_documents(news_documents)
    print(
        f"Completed splitting news for {company_name}, total chunks: {len(split_news_docs)}"
    )

    collection_name = company_name_to_company_id(company_name)

    if os.path.exists(db_manager.persist_directory):
        vector_db = Chroma(
            persist_directory=db_manager.persist_directory,
            embedding_function=db_manager.embeddings,
            collection_name=collection_name,
        )
        vector_db.add_documents(split_news_docs)
        print(
            f"Appended {len(split_news_docs)} news chunks to {company_name} vector database"
        )
    else:
        Chroma.from_documents(
            documents=split_news_docs,
            embedding=db_manager.embeddings,
            persist_directory=db_manager.persist_directory,
            collection_name=collection_name,
        )
        print(
            f"No existing vector database found, created new database for {company_name}"
        )

    db_manager.check_all_docs_num_by_company_name(company_name)


def add_all_company_news_to_chroma_by_company_name():
    all_company_info_path = "./company_info.json"

    try:
        with open(all_company_info_path, "r", encoding="utf-8") as f:
            company_info = json.load(f)
    except FileNotFoundError:
        print(f"Error: Company info file not found {all_company_info_path}")
        return
    except json.JSONDecodeError:
        print(f"Error: Invalid JSON format in {all_company_info_path}")
        return

    for company_name, _ in company_info.items():
        print(f"\nProcessing company: {company_name}")
        add_company_news_to_chroma_by_company_name(company_name)
