#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import sys
import json
import ollama
import subprocess
from typing import List, Dict, Any, Optional
import re
from pathlib import Path

# Добавляем родительскую папку в sys.path, чтобы импорт ontology_utils работал
current_dir = Path(__file__).parent
if str(current_dir) not in sys.path:
    sys.path.append(str(current_dir))

from ontology_utils import OntologyInfo, get_sample_data
from SPARQLWrapper import SPARQLWrapper, JSON, GET

class RAGPipeline:
    """RAG-агент с автоматическим выбором модели и динамической онтологией."""

    def __init__(self, model_name: Optional[str] = None, fuseki_dataset: str = "ds"):
        """
        Инициализация.
        :param model_name: Предпочитаемая модель Ollama.
        :param fuseki_dataset: Имя датасета в Fuseki (для получения примеров).
        """
        self.fuseki_query_endpoint = f"http://localhost:3030/{fuseki_dataset}/query"
        self._init_ollama(model_name)
        self._init_ontology()

    def _init_ollama(self, model_name: Optional[str]):
        """Выбор доступной модели Ollama."""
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

    def _init_ontology(self):
        """Загружает онтологию и кэширует её описание."""
        try:
            self.ontology_info = OntologyInfo()
            self.schema_description = self.ontology_info.generate_schema_text()
            print("✅ Онтология загружена, схема готова")
        except Exception as e:
            print(f"❌ Ошибка загрузки онтологии: {e}")
            self.schema_description = "# Онтология временно недоступна"
            self.ontology_info = None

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

    # ---------- Извлечение фактов о студентах ----------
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

            # Нормализация ключей
            normalized_facts = []
            key_mapping = {
                'full_name': ['full_name', 'fullName', 'fullname', 'фио', 'name'],
                'group': ['group', 'groupName', 'group_name', 'группа'],
                'course': ['course', 'курс'],
                'student_id': ['student_id', 'studentId', 'studentid', 'id', 'номер'],
                'social_status': ['social_status', 'socialStatus', 'socialstatus', 'status', 'социальный статус'],
                'average_grade': ['average_grade', 'averageGrade', 'avg_grade', 'avgGrade', 'средний балл', 'gpa']
            }
            for fact in facts:
                normalized = {}
                for target_key, possible_keys in key_mapping.items():
                    for key in possible_keys:
                        if key in fact:
                            normalized[target_key] = fact[key]
                            break
                if not normalized.get('full_name'):
                    continue
                # Приведение типов
                if 'course' in normalized:
                    try:
                        normalized['course'] = int(float(normalized['course']))
                    except:
                        normalized['course'] = 0
                if 'average_grade' in normalized:
                    try:
                        normalized['average_grade'] = float(normalized['average_grade'])
                    except:
                        normalized['average_grade'] = 0.0
                normalized_facts.append(normalized)

            print(f"✅ Извлечено {len(normalized_facts)} фактов о студентах (после нормализации)")
            return normalized_facts

        except Exception as e:
            print(f"❌ Ошибка извлечения данных студентов: {e}")
            return []

    # ---------- Генерация SPARQL с использованием онтологии и примеров ----------
    def natural_language_to_sparql(self, question: str) -> str:
        """Генерирует SPARQL-запрос с автодобавлением префиксов."""
        if not self.model_name:
            print("❌ Модель не выбрана.")
            return ""

        sample_data = get_sample_data(self.fuseki_query_endpoint, limit=3)

        prompt = f"""
Ты — эксперт по SPARQL. Твоя задача — преобразовать вопрос пользователя на русском языке в корректный SPARQL SELECT запрос.
Используй предоставленную схему онтологии и примеры данных.

{'-' * 60}
{self.schema_description}
{'-' * 60}

{sample_data}
{'-' * 60}

ИНСТРУКЦИИ:
1. Всегда используй префикс `PREFIX : <http://www.semanticweb.org/scholarship/ontology#>`.
2. **НИКОГДА не используй явные типы данных** (например, `^^xsd:decimal`, `^^xsd:string`).  
   Просто пиши значения в кавычках: `"5"`, `"Иванов"`.
3. Возвращай ТОЛЬКО SPARQL запрос (без пояснений, без обрамления ```, без комментариев).
4. Если в вопросе просят «все данные» или «всё хранилище», используй:
   SELECT * WHERE {{ ?s ?p ?o }} LIMIT 10
5. Если запрос подразумевает фильтрацию (например, «выше», «ниже», «равно»), используй FILTER.
6. Не выдумывай свойства или классы — только те, что указаны в онтологии.
7. Если запрос невозможно выполнить из-за ограничений онтологии, верни: `# Вопрос выходит за пределы текущей онтологии.`

ПРИМЕРЫ:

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

Вопрос: "Студенты со средним баллом выше 4.5"
SPARQL:
PREFIX : <http://www.semanticweb.org/scholarship/ontology#>
SELECT ?student ?fullName ?averageGrade
WHERE {{
    ?student a :Student .
    ?student :fullName ?fullName .
    ?student :averageGrade ?averageGrade .
    FILTER(?averageGrade > 4.5)
}}

Вопрос: "Покажи все данные в хранилище"
SPARQL:
PREFIX : <http://www.semanticweb.org/scholarship/ontology#>
SELECT * WHERE {{ ?s ?p ?o }} LIMIT 10

ТЕПЕРЬ ТВОЯ ОЧЕРЕДЬ. Сгенерируй SPARQL-запрос для вопроса:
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

            # Добавляем PREFIX :, если его нет
            if 'PREFIX :' not in query:
                query = 'PREFIX : <http://www.semanticweb.org/scholarship/ontology#>\n' + query

            # Убираем случайные `^^xsd:...` (если вдруг модель проигнорировала инструкцию)
            query = re.sub(r'\^\^xsd:[a-zA-Z]+', '', query)

            # Убираем лишние пустые строки
            query = re.sub(r'\n\s*\n', '\n', query)

            print(f"🔍 Сгенерирован SPARQL запрос:\n{query}")
            return query

        except Exception as e:
            print(f"❌ Ошибка генерации SPARQL: {e}")
            return ""

    # ---------- Генерация ответа на естественном языке (улучшенная) ----------
    def generate_answer(self, question: str, data: List[Dict[str, Any]]) -> str:
        """Формирует естественно-языковой ответ на основе данных и вопроса."""
        if not self.model_name:
            return "❌ Модель не выбрана."
        if not data:
            return "❌ Нет данных для формирования ответа."

        data_str = json.dumps(data, ensure_ascii=False, indent=2)

        prompt = f"""
Ты — ассистент системы управления стипендиями. Твоя задача — дать краткий, понятный ответ на русском языке на основе полученных данных.

Вопрос пользователя: "{question}"

Данные из базы знаний:
{data_str}

Инструкции:
- Если в данных есть несколько записей, перечисли их в виде списка или кратко обобщи.
- Если данные содержат имена, группы, суммы — обязательно укажи их.
- Не выдумывай информацию, которой нет в данных.
- Ответ должен быть не более 3–4 предложений.
- Используй естественный, дружелюбный тон.

Примеры:

Вопрос: "Покажи всех студентов"
Данные: [{{"fullName": "Иванов П.С.", "groupName": "ИВТ-421"}}, {{"fullName": "Петрова А.В.", "groupName": "ИВТ-422"}}]
Ответ: "В базе данных найдено 2 студента: Иванов П.С. (группа ИВТ-421) и Петрова А.В. (группа ИВТ-422)."

Вопрос: "Какой размер академической стипендии?"
Данные: [{{"scholarshipName": "Государственная академическая стипендия", "amount": 2000}}]
Ответ: "Размер академической стипендии составляет 2000 рублей."

Вопрос: "Кто имеет право на социальную стипендию?"
Данные: [{{"fullName": "Сидоров А.И.", "socialStatus": "сирота"}}, {{"fullName": "Смирнова Е.Д.", "socialStatus": "инвалид"}}]
Ответ: "Социальная стипендия положена: Сидоров А.И. (сирота) и Смирнова Е.Д. (инвалид)."

Теперь сформулируй ответ для текущего вопроса и данных.

Ответ:
"""
        try:
            response = ollama.chat(
                model=self.model_name,
                messages=[{"role": "user", "content": prompt}],
                options={"temperature": 0.3, "max_tokens": 400}
            )
            return response['message']['content'].strip()
        except Exception as e:
            print(f"❌ Ошибка генерации ответа: {e}")
            return "❌ Не удалось сформулировать ответ."
