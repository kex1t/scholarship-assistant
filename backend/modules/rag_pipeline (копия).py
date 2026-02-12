#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import json
import ollama
import subprocess
from typing import List, Dict, Any, Optional
import re

class RAGPipeline:
    """RAG-агент с автоматическим выбором доступной модели Ollama"""
    
    def __init__(self, model_name: Optional[str] = None):
        """
        Инициализация RAG-агента.
        Если model_name указана и доступна — используется она.
        Иначе автоматически выбирается первая подходящая модель.
        """
        # Получаем список доступных моделей
        available_models = self._get_available_models()
        
        if not available_models:
            print("⚠️ В Ollama не найдено ни одной модели.")
            print("👉 Установите модель, например: ollama pull llama3.2:3b")
            self.model_name = None
            return
        
        # Выбираем модель
        if model_name and model_name in available_models:
            self.model_name = model_name
            print(f"🤖 Используется указанная модель: {self.model_name}")
        else:
            # Автовыбор: первая модель, не содержащая 'embed' (чтобы не брать эмбеддинговые)
            selected = None
            for model in available_models:
                if 'embed' not in model.lower():
                    selected = model
                    break
            if not selected:
                selected = available_models[0]  # если все модели содержат 'embed' — берём первую
            self.model_name = selected
            print(f"🤖 Автоматически выбрана модель: {self.model_name}")
        
        print(f"📋 Доступные модели: {', '.join(available_models)}")
        
        # Проверяем доступность Ollama (опционально)
        try:
            ollama.list()
            print("✅ Ollama доступна")
        except Exception as e:
            print(f"⚠️ Ollama не отвечает: {e}")
    
    def _get_available_models(self) -> List[str]:
        """Получение списка установленных моделей Ollama через subprocess."""
        models = []
        try:
            # Запускаем ollama list и парсим вывод
            result = subprocess.run(
                ['ollama', 'list'], 
                capture_output=True, 
                text=True, 
                check=False  # не выкидываем исключение при ошибке
            )
            if result.returncode == 0:
                lines = result.stdout.strip().split('\n')
                # Первая строка — заголовок, пропускаем
                for line in lines[1:]:
                    if line.strip():
                        parts = line.split()
                        if parts:
                            models.append(parts[0])
            else:
                print(f"⚠️ Ошибка выполнения ollama list: {result.stderr}")
        except FileNotFoundError:
            print("❌ Ollama не установлена или не найдена в PATH")
        except Exception as e:
            print(f"❌ Не удалось получить список моделей: {e}")
        return models
    
    # ---------- МЕТОДЫ ИЗВЛЕЧЕНИЯ ФАКТОВ (БЕЗ ИЗМЕНЕНИЙ) ----------
    
    def extract_scholarship_facts(self, document_text: str) -> List[Dict[str, Any]]:
        """Извлечение информации о стипендиях из документа"""
        if not self.model_name:
            print("❌ Модель не выбрана. Невозможно выполнить запрос.")
            return []
        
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
        if not self.model_name:
            print("❌ Модель не выбрана. Невозможно выполнить запрос.")
            return []
        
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
        if not self.model_name:
            print("❌ Модель не выбрана. Невозможно выполнить запрос.")
            return ""
        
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