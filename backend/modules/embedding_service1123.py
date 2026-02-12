#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import os
import chromadb
from chromadb.config import Settings
from sentence_transformers import SentenceTransformer
from typing import List, Dict, Any
import hashlib

class EmbeddingService:
    """Сервис для создания эмбеддингов и работы с ChromaDB"""
    
    def __init__(self, model_name="intfloat/multilingual-e5-small", persist_directory="./chroma_db"):
        print(f"🔄 Загрузка модели эмбеддингов: {model_name}")
        self.model = SentenceTransformer(model_name)
        self.persist_directory = persist_directory
        
        # Создаем директорию для ChromaDB
        import os
home_dir = os.path.expanduser("~")
persist_directory = os.path.join(home_dir, "scholarship-assistant", "backend", "chroma_db")
os.makedirs(persist_directory, exist_ok=True)
        
        # Инициализируем ChromaDB клиент
        self.chroma_client = chromadb.PersistentClient(
            path=persist_directory,
            settings=Settings(anonymized_telemetry=False)
        )
        
        # Создаем или получаем коллекцию
        self.collection_name = "scholarship_documents"
        
        try:
            self.collection = self.chroma_client.get_collection(self.collection_name)
            print(f"📚 Коллекция '{self.collection_name}' загружена")
        except:
            self.collection = self.chroma_client.create_collection(
                name=self.collection_name,
                metadata={"hnsw:space": "cosine"}
            )
            print(f"✅ Создана новая коллекция '{self.collection_name}'")
    
    def create_embeddings(self, texts: List[str]) -> List[List[float]]:
        """Создание эмбеддингов для списка текстов"""
        embeddings = self.model.encode(texts, normalize_embeddings=True)
        return embeddings.tolist()
    
    def add_chunks(self, chunks: List[Dict[str, Any]]) -> None:
        """Добавление чанков в векторное хранилище"""
        
        texts = [chunk['text'] for chunk in chunks]
        ids = [chunk['id'] for chunk in chunks]
        
        # Создаем эмбеддинги
        embeddings = self.create_embeddings(texts)
        
        # Подготавливаем метаданные
        metadatas = []
        for chunk in chunks:
            meta = chunk['metadata'].copy()
            meta['text_preview'] = chunk['text'][:100] + "..."
            metadatas.append(meta)
        
        # Добавляем в ChromaDB
        self.collection.upsert(
            ids=ids,
            embeddings=embeddings,
            documents=texts,
            metadatas=metadatas
        )
        
        print(f"✅ Добавлено {len(chunks)} чанков в векторное хранилище")
    
    def semantic_search(self, query: str, n_results: int = 5) -> List[Dict[str, Any]]:
        """Семантический поиск по векторному хранилищу"""
        
        # Создаем эмбеддинг запроса
        query_embedding = self.create_embeddings([query])[0]
        
        # Ищем
        results = self.collection.query(
            query_embeddings=[query_embedding],
            n_results=n_results,
            include=["documents", "metadatas", "distances"]
        )
        
        # Форматируем результат
        formatted_results = []
        for i in range(len(results['ids'][0])):
            formatted_results.append({
                'id': results['ids'][0][i],
                'text': results['documents'][0][i],
                'metadata': results['metadatas'][0][i],
                'similarity': 1 - results['distances'][0][i]  # Конвертируем расстояние в сходство
            })
        
        return formatted_results
    
    def get_collection_stats(self) -> Dict[str, Any]:
        """Статистика коллекции"""
        count = self.collection.count()
        return {
            'collection_name': self.collection_name,
            'total_chunks': count
        }
