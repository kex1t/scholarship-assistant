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
        """Инициализация с автовыбором модели"""
        available_models = self._get_available_models()

        if not available_models:
            print("⚠️ В Ollama не найдено ни одной модели.")
            print("👉 Установите модель, например: ollama pull llama3.2:3b")
            self.model_name = None
            return

        if model_name and model_name in available_models:
            self.model_name = model_name
            print(f"🤖 Используется указанная модель: {self.model_name}")
        else:
            selected = None
            for model in available_models:
                if 'embed' not in model.lower():
                    selected = model
                    break
            if not selected:
                selected = available_models[0]
            self.model_name = selected
            print(f"🤖 Автоматически выбрана модель: {self.model_name}")

        print(f"📋 Доступные модели: {', '.join(available_models)}")

        try:
            ollama.list()
            print("✅ Ollama доступна")
        except Exception as e:
            print(f"⚠️ Ollama не отвечает: {e}")

    def _get_available_models(self) -> List[str]:
        models = []
        try:
            result = subprocess.run(
                ['ollama', 'list'],
                capture_output=True,
                text=True,
                check=False
            )
            if result.returncode == 0:
                lines = result.stdout.strip().split('\n')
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

    # ---------- Извлечение фактов о стипендиях ----------
    def extract_scholarship_facts(self, document_text: str) -> List[Dict[str, Any]]:
        if not self.model_name:
            print("❌ Модель не выбрана.")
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
            content = re.sub(r'```json\s*', '', content)
            content = re.sub(r'```\s*', '', content)

            facts = json.loads(content)
            if isinstance(facts, dict):
                facts = [facts]

            print(f"✅ Извлечено {len(facts)} фактов о стипендиях")
            return facts
        except Exception as e:
            print(f"❌ Ошибка извлечения фактов: {e}")
            return []

    # ---------- Извлечение фактов о студентах (ИСПРАВЛЕНО) ----------
    def extract_student_facts(self, document_text: str) -> List[Dict[str, Any]]:
        if not self.model_name:
            print("❌ Модель не выбрана.")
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

            # Пытаемся распарсить JSON
            try:
                facts = json.loads(content)
            except json.JSONDecodeError:
                match = re.search(r'\[\s*\{.*\}\s*\]', content, re.DOTALL)
                if match:
                    facts = json.loads(match.group())
                else:
                    print("❌ Не удалось извлечь JSON из ответа LLM")
                    return []

            if isinstance(facts, dict):
                facts = [facts]

            # ---------- НОРМАЛИЗАЦИЯ КЛЮЧЕЙ ----------
            normalized_facts = []
            for fact in facts:
                normalized = {}
                # Сопоставление возможных вариантов ключей
                key_mapping = {
                    'full_name': ['full_name', 'fullName', 'fullname', 'фио', 'name'],
                    'group': ['group', 'groupName', 'group_name', 'группа'],
                    'course': ['course', 'курс'],
                    'student_id': ['student_id', 'studentId', 'studentid', 'id', 'номер'],
                    'social_status': ['social_status', 'socialStatus', 'socialstatus', 'status', 'социальный статус'],
                    'average_grade': ['average_grade', 'averageGrade', 'avg_grade', 'avgGrade', 'средний балл', 'gpa']
                }

                for target_key, possible_keys in key_mapping.items():
                    for key in possible_keys:
                        if key in fact:
                            normalized[target_key] = fact[key]
                            break

                # Если full_name не найден — пропускаем
                if not normalized.get('full_name'):
                    continue

                # Приведение типов
                if 'course' in normalized:
                    try:
                        normalized['course'] = int(float(normalized['course']))
                    except (ValueError, TypeError):
                        normalized['course'] = 0

                if 'average_grade' in normalized:
                    try:
                        normalized['average_grade'] = float(normalized['average_grade'])
                    except (ValueError, TypeError):
                        normalized['average_grade'] = 0.0

                normalized_facts.append(normalized)

            print(f"✅ Извлечено {len(normalized_facts)} фактов о студентах (после нормализации)")
            return normalized_facts

        except Exception as e:
            print(f"❌ Ошибка извлечения данных студентов: {e}")
            return []

    # ---------- Генерация SPARQL из естественного языка ----------
    def natural_language_to_sparql(self, question: str) -> str:
        if not self.model_name:
            print("❌ Модель не выбрана.")
            return ""

        prompt = f"""
        Ты — эксперт по SPARQL. Перед тобой онтология управления стипендиями.

        КЛАССЫ:
        - :Student — студент
        - :Scholarship — стипендия
        - :Appointment — назначение стипендии (связь студента и стипендии)
        - :Order — приказ
        - :RegulatoryDocument — нормативный документ
        - :AcademicRecord — успеваемость
        - :Department — кафедра/институт

        СВОЙСТВА (Data properties):
        - :fullName — ФИО студента
        - :groupName — группа
        - :course — курс
        - :studentId — номер студенческого
        - :hasSocialStatus — социальный статус
        - :averageGrade — средний балл
        - :scholarshipName — название стипендии
        - :amount — размер стипендии
        - :orderNumber — номер приказа
        - :orderDate — дата приказа
        - :appointmentDate — дата назначения

        СВЯЗИ (Object properties):
        - :hasStudent — связывает :Appointment с :Student
        - :hasScholarship — связывает :Appointment с :Scholarship
        - :approvedByOrder — связывает :Appointment с :Order
        - :basedOnDocument — связывает :Appointment с :RegulatoryDocument
        - :studiesAt — связывает :Student с :Department
        - :hasAcademicRecord — связывает :Student с :AcademicRecord

        ПРИМЕРЫ ЗАПРОСОВ:

        Вопрос: "Покажи всех студентов"
        SPARQL:
        PREFIX : <http://www.semanticweb.org/scholarship/ontology#>
        SELECT ?student ?fullName ?groupName ?course
        WHERE {{
            ?student a :Student .
            ?student :fullName ?fullName .
            ?student :groupName ?groupName .
            OPTIONAL {{ ?student :course ?course . }}
        }}

        Вопрос: "Кто получает социальную стипендию?"
        SPARQL:
        PREFIX : <http://www.semanticweb.org/scholarship/ontology#>
        SELECT ?student ?fullName ?scholarshipName ?amount
        WHERE {{
            ?appointment a :Appointment .
            ?appointment :hasStudent ?student .
            ?appointment :hasScholarship ?scholarship .
            ?student :fullName ?fullName .
            ?scholarship :scholarshipName ?scholarshipName .
            ?scholarship :amount ?amount .
            FILTER(CONTAINS(LCASE(?scholarshipName), "социальная"))
        }}

        Вопрос: "Какой размер академической стипендии?"
        SPARQL:
        PREFIX : <http://www.semanticweb.org/scholarship/ontology#>
        SELECT ?scholarshipName ?amount
        WHERE {{
            ?scholarship a :Scholarship .
            ?scholarship :scholarshipName ?scholarshipName .
            ?scholarship :amount ?amount .
            FILTER(CONTAINS(LCASE(?scholarshipName), "академическая"))
        }}

        ТЕПЕРЬ ТВОЯ ОЧЕРЕДЬ. Сгенерируй ТОЛЬКО SPARQL-запрос (без пояснений, без комментариев, без обрамления ```) для вопроса:
        {question}

        SPARQL:
        """

        try:
            response = ollama.chat(
                model=self.model_name,
                messages=[{"role": "user", "content": prompt}],
                options={"temperature": 0.1, "max_tokens": 500}
            )

            query = response['message']['content'].strip()
            query = re.sub(r'^```sparql\s*', '', query)
            query = re.sub(r'\s*```$', '', query)

            if 'PREFIX' not in query:
                query = 'PREFIX : <http://www.semanticweb.org/scholarship/ontology#>\n' + query

            query = re.sub(r'\n\s*\n', '\n', query)

            print(f"🔍 Сгенерирован SPARQL запрос:\n{query}")
            return query

        except Exception as e:
            print(f"❌ Ошибка генерации SPARQL: {e}")
            return ""

    # ---------- Генерация ответа на естественном языке ----------
    def generate_answer(self, question: str, data: List[Dict[str, Any]]) -> str:
        if not self.model_name:
            return "❌ Модель не выбрана."
        if not data:
            return "❌ Нет данных для формирования ответа."

        data_str = json.dumps(data, ensure_ascii=False, indent=2)

        prompt = f"""
        Ты — ассистент системы управления стипендиями.

        Вопрос пользователя: "{question}"

        На основе запроса к базе знаний получены следующие данные:
        {data_str}

        Сформулируй краткий, понятный ответ на русском языке.
        - Если данных нет — скажи об этом.
        - Если есть — перечисли основные сведения (имена, названия стипендий, суммы и т.п.).
        - Не добавляй от себя лишней информации.
        - Ответ должен быть не более 3-4 предложений.

        Ответ:
        """

        try:
            response = ollama.chat(
                model=self.model_name,
                messages=[{"role": "user", "content": prompt}],
                options={"temperature": 0.3, "max_tokens": 300}
            )
            return response['message']['content'].strip()
        except Exception as e:
            print(f"❌ Ошибка генерации ответа: {e}")
            return "❌ Не удалось сформулировать ответ."
