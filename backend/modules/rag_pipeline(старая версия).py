#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import json
import ollama
from typing import List, Dict, Any, Optional
import re

class RAGPipeline:
    """RAG-агент для извлечения фактов из документов"""
    
    def __init__(self, model_name="llama3.2:3b"):
        self.model_name = model_name
        print(f"🤖 Инициализация RAG-агента с моделью: {model_name}")
        
        # Проверяем доступность модели
        try:
            ollama.list()
            print("✅ Ollama доступна")
        except Exception as e:
            print(f"❌ Ollama недоступна: {e}")
            print("Запустите: ollama pull llama3.2:3b")
    
    def extract_scholarship_facts(self, document_text: str) -> List[Dict[str, Any]]:
        """Извлечение информации о стипендиях из документа"""
        
        prompt = f"""
        Ты - система извлечения структурированной информации о стипендиях.
        Проанализируй текст документа и извлеки ВСЕ упоминания о стипендиях.

        ВЕРНИ ТОЛЬКО JSON-МАССИВ, без пояснений, без markdown, без ```json.
        
        Формат каждого элемента:
        {{
            "scholarship_name": "название стипендии",
            "amount": число (размер в рублях),
            "criteria": "критерии назначения",
            "category": "academic/social/special",
            "source": "название документа",
            "order_number": "номер приказа (если есть)",
            "order_date": "дата приказа (если есть)"
        }}

        Текст документа:
        {document_text[:2000]}
        """
        
        try:
            response = ollama.chat(
                model=self.model_name,
                messages=[{"role": "user", "content": prompt}],
                options={"temperature": 0.1}
            )
            
            content = response['message']['content'].strip()
            
            # Очищаем ответ от markdown
            content = re.sub(r'```json\s*', '', content)
            content = re.sub(r'```\s*', '', content)
            
            # Парсим JSON
            facts = json.loads(content)
            if isinstance(facts, dict):
                facts = [facts]
            
            print(f"✅ Извлечено {len(facts)} фактов о стипендиях")
            return facts
            
        except Exception as e:
            print(f"❌ Ошибка извлечения фактов: {e}")
            return []
    
    def extract_student_facts(self, document_text: str) -> List[Dict[str, Any]]:
        """Извлечение информации о студентах"""
        
        prompt = f"""
        Ты - система извлечения информации о студентах.
        Найди в тексте все упоминания студентов и их данных.

        ВЕРНИ ТОЛЬКО JSON-МАССИВ, без пояснений.
        
        Формат:
        {{
            "full_name": "ФИО студента",
            "group": "название группы",
            "course": курс (число),
            "student_id": "номер студенческого (если есть)",
            "social_status": "сирота/инвалид/малоимущий/нет",
            "average_grade": средний балл (число, если есть)
        }}

        Текст:
        {document_text[:2000]}
        """
        
        try:
            response = ollama.chat(
                model=self.model_name,
                messages=[{"role": "user", "content": prompt}],
                options={"temperature": 0.1}
            )
            
            content = response['message']['content'].strip()
            content = re.sub(r'```json\s*|```\s*', '', content)
            
            facts = json.loads(content)
            if isinstance(facts, dict):
                facts = [facts]
            
            print(f"✅ Извлечено {len(facts)} фактов о студентах")
            return facts
            
        except Exception as e:
            print(f"❌ Ошибка извлечения данных студентов: {e}")
            return []
    
    def natural_language_to_sparql(self, question: str, ontology_context: str = "") -> str:
        """Конвертация естественного языка в SPARQL-запрос"""
        
        prompt = f"""
        Ты - SPARQL-генератор. Конвертируй вопрос на русском в SPARQL SELECT запрос.
        
        Контекст онтологии:
        - Класс :Student - студенты, свойства: :fullName, :groupName, :course, :studentId, :hasSocialStatus
        - Класс :Scholarship - стипендии, свойства: :scholarshipName, :amount
        - Класс :Appointment - назначения, связи: :hasStudent, :hasScholarship, :approvedByOrder
        - Класс :Order - приказы, свойства: :orderNumber, :orderDate
        
        Правила:
        1. Всегда используй префикс PREFIX : <http://www.semanticweb.org/scholarship/ontology#>
        2. Возвращай ТОЛЬКО SPARQL запрос, без пояснений
        3. Используй FILTER для условий
        
        Вопрос: {question}
        
        SPARQL:
        """
        
        try:
            response = ollama.chat(
                model=self.model_name,
                messages=[{"role": "user", "content": prompt}],
                options={"temperature": 0.1}
            )
            
            query = response['message']['content'].strip()
            
            # Очищаем от пояснений
            if 'PREFIX' not in query:
                query = 'PREFIX : <http://www.semanticweb.org/scholarship/ontology#>\n' + query
            
            print(f"🔍 Сгенерирован SPARQL запрос")
            return query
            
        except Exception as e:
            print(f"❌ Ошибка генерации SPARQL: {e}")
            return ""