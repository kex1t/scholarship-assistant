#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import os
import chromadb
from chromadb.config import Settings
from sentence_transformers import SentenceTransformer
from typing import List, Dict, Any, Optional
import hashlib
from pathlib import Path

class EmbeddingService:
    """
    Сервис для создания эмбеддингов и работы с ChromaDB.
    Использует абсолютные пути для гарантии доступа независимо от рабочей директории.
    """
    
    def __init__(
        self, 
        model_name: str = "intfloat/multilingual-e5-small",
        persist_directory: Optional[str] = None,
        collection_name: str = "scholarship_documents"
    ):
        """
        Инициализация сервиса эмбеддингов.
        
        Args:
            model_name: Название модели sentence-transformers
            persist_directory: Директория для хранения ChromaDB (если None - используется ~/scholarship-assistant/backend/chroma_db)
            collection_name: Имя коллекции в ChromaDB
        """
        print(f"🔄 Загрузка модели эмбеддингов: {model_name}")
        self.model = SentenceTransformer(model_name)
        self.collection_name = collection_name
        
        # --- ИСПРАВЛЕНИЕ ПУТИ ---
        if persist_directory is None:
            # Строим абсолютный путь от домашней директории
            home_dir = Path.home()
            self.persist_directory = str(home_dir / "scholarship-assistant" / "backend" / "chroma_db")
        else:
            # Если путь передан, преобразуем в абсолютный относительно home при необходимости
            p = Path(persist_directory)
            if not p.is_absolute():
                p = Path.home() / p
            self.persist_directory = str(p)
        
        # Создаём директорию с правами пользователя
        os.makedirs(self.persist_directory, exist_ok=True)
        print(f"📁 Директория для ChromaDB: {self.persist_directory}")
        
        # Проверка прав записи
        if not os.access(self.persist_directory, os.W_OK):
            raise PermissionError(f"Нет прав на запись в {self.persist_directory}")
        
        # --- Инициализация ChromaDB ---
        try:
            self.chroma_client = chromadb.PersistentClient(
                path=self.persist_directory,
                settings=Settings(anonymized_telemetry=False)
            )
            print("✅ ChromaDB клиент инициализирован")
        except Exception as e:
            print(f"❌ Ошибка инициализации ChromaDB: {e}")
            raise
        
        # --- Получение или создание коллекции ---
        try:
            self.collection = self.chroma_client.get_collection(self.collection_name)
            print(f"📚 Коллекция '{self.collection_name}' загружена")
        except Exception:
            self.collection = self.chroma_client.create_collection(
                name=self.collection_name,
                metadata={"hnsw:space": "cosine"}
            )
            print(f"✅ Создана новая коллекция '{self.collection_name}'")
    
    def create_embeddings(self, texts: List[str]) -> List[List[float]]:
        """Создание эмбеддингов для списка текстов."""
        embeddings = self.model.encode(texts, normalize_embeddings=True)
        return embeddings.tolist()
    
    def add_chunks(self, chunks: List[Dict[str, Any]]) -> None:
        """Добавление чанков в векторное хранилище."""
        if not chunks:
            print("⚠️ Нет чанков для добавления")
            return
        
        texts = [chunk['text'] for chunk in chunks]
        ids = [chunk['id'] for chunk in chunks]
        
        # Создаём эмбеддинги
        embeddings = self.create_embeddings(texts)
        
        # Подготавливаем метаданные
        metadatas = []
        for chunk in chunks:
            meta = chunk.get('metadata', {}).copy()
            meta['text_preview'] = chunk['text'][:100] + "..."
            metadatas.append(meta)
        
        # Добавляем в ChromaDB
        try:
            self.collection.upsert(
                ids=ids,
                embeddings=embeddings,
                documents=texts,
                metadatas=metadatas
            )
            print(f"✅ Добавлено {len(chunks)} чанков в векторное хранилище")
        except Exception as e:
            print(f"❌ Ошибка при добавлении в ChromaDB: {e}")
            raise
    
    def semantic_search(
        self, 
        query: str, 
        n_results: int = 5,
        filter_criteria: Optional[Dict[str, str]] = None
    ) -> List[Dict[str, Any]]:
        """
        Семантический поиск по векторному хранилищу.
        
        Args:
            query: Поисковый запрос
            n_results: Количество результатов
            filter_criteria: Фильтр по метаданным (например, {"source": "polozhenie.pdf"})
        
        Returns:
            Список найденных документов с метаданными и оценкой сходства
        """
        # Создаём эмбеддинг запроса
        query_embedding = self.create_embeddings([query])[0]
        
        # Выполняем поиск
        try:
            results = self.collection.query(
                query_embeddings=[query_embedding],
                n_results=n_results,
                where=filter_criteria,
                include=["documents", "metadatas", "distances"]
            )
        except Exception as e:
            print(f"❌ Ошибка при поиске в ChromaDB: {e}")
            return []
        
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
        """Статистика коллекции."""
        try:
            count = self.collection.count()
            return {
                'collection_name': self.collection_name,
                'total_chunks': count,
                'persist_directory': self.persist_directory
            }
        except Exception as e:
            print(f"❌ Ошибка получения статистики: {e}")
            return {
                'collection_name': self.collection_name,
                'total_chunks': 0,
                'error': str(e)
            }
    
    def delete_collection(self) -> bool:
        """Удаление коллекции (осторожно!)."""
        try:
            self.chroma_client.delete_collection(self.collection_name)
            print(f"🗑️ Коллекция '{self.collection_name}' удалена")
            return True
        except Exception as e:
            print(f"❌ Ошибка удаления коллекции: {e}")
            return False