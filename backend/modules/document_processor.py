#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import os
import hashlib
from typing import List, Dict, Any
from pathlib import Path

from PyPDF2 import PdfReader
from docx import Document

class DocumentProcessor:
    """Парсинг документов и разбивка на чанки"""
    
    def __init__(self, chunk_size=512, chunk_overlap=50):
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
    
    def extract_text_from_pdf(self, pdf_path: str) -> str:
        """Извлечение текста из PDF"""
        text = ""
        try:
            reader = PdfReader(pdf_path)
            for page in reader.pages:
                text += page.extract_text() + "\n"
        except Exception as e:
            print(f"❌ Ошибка чтения PDF {pdf_path}: {e}")
        return text
    
    def extract_text_from_docx(self, docx_path: str) -> str:
        """Извлечение текста из DOCX"""
        text = ""
        try:
            doc = Document(docx_path)
            for para in doc.paragraphs:
                text += para.text + "\n"
        except Exception as e:
            print(f"❌ Ошибка чтения DOCX {pdf_path}: {e}")
        return text
    
    def split_into_chunks(self, text: str) -> List[Dict[str, Any]]:
        """Разбивка текста на смысловые фрагменты"""
        chunks = []
        
        # Простая разбивка по предложениям
        sentences = text.replace('\n', ' ').split('. ')
        
        current_chunk = ""
        chunk_id = 0
        
        for sentence in sentences:
            if len(current_chunk) + len(sentence) < self.chunk_size:
                current_chunk += sentence + ". "
            else:
                # Сохраняем текущий чанк
                chunk_hash = hashlib.md5(current_chunk.encode()).hexdigest()
                chunks.append({
                    'id': chunk_hash,
                    'text': current_chunk.strip(),
                    'chunk_id': chunk_id,
                    'metadata': {}
                })
                chunk_id += 1
                current_chunk = sentence + ". "
        
        # Добавляем последний чанк
        if current_chunk:
            chunk_hash = hashlib.md5(current_chunk.encode()).hexdigest()
            chunks.append({
                'id': chunk_hash,
                'text': current_chunk.strip(),
                'chunk_id': chunk_id,
                'metadata': {}
            })
        
        return chunks
    
    def process_file(self, file_path: str) -> List[Dict[str, Any]]:
        """Полный цикл обработки файла"""
        file_path = str(file_path)
        print(f"📄 Обработка файла: {os.path.basename(file_path)}")
        
        # Определяем тип файла
        ext = file_path.lower().split('.')[-1]
        
        if ext == 'pdf':
            text = self.extract_text_from_pdf(file_path)
        elif ext == 'docx':
            text = self.extract_text_from_docx(file_path)
        elif ext == 'txt':
            with open(file_path, 'r', encoding='utf-8') as f:
                text = f.read()
        else:
            raise ValueError(f"Неподдерживаемый формат: {ext}")
        
        # Разбиваем на чанки
        chunks = self.split_into_chunks(text)
        
        # Добавляем метаданные
        for chunk in chunks:
            chunk['metadata'] = {
                'source': os.path.basename(file_path),
                'file_type': ext,
                'chunk_index': chunk['chunk_id']
            }
        
        print(f"✅ Создано {len(chunks)} чанков")
        return chunks