#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import sys
import json
import ollama
import subprocess
from typing import List, Dict, Any, Optional
import re
from pathlib import Path

# === ИСПРАВЛЕНИЕ ИМПОРТА ===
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
        """Генерирует SPARQL-запрос, динамически используя схему онтологии и примеры данных."""
        if not self.model_name:
            print("❌ Модель не выбрана.")
            return ""

        # Получаем описание схемы (кэшировано в __init__)
        schema = getattr(self, 'schema_description', '# Схема не загружена')
        
        # Получаем примеры данных из Fuseki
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
2. Возвращай ТОЛЬКО SPARQL запрос (без пояснений, без обрамления ```, без комментариев).
3. Если в вопросе просят «все данные» или «всё хранилище», используй:
   SELECT * WHERE {{ ?s ?p ?o }} LIMIT 10
4. Если запрос подразумевает фильтрацию (например, «выше», «ниже», «равно»), используй FILTER.
5. Не выдумывай свойства или классы — только те, что указаны в онтологии.
6. Если запрос невозможно выполнить из-за ограничений онтологии, верни: `# Вопрос выходит за пределы текущей онтологии.`

ПРИМЕРЫ (НО ОБЯЗАТЕЛЬНО УЧИТЫВАЙ ТОЛЬКО ЧТО ВЫШЕ, ЭТИ ПРИМЕРЫ МОГУТ БЫТЬ НЕПОЛНЫМИ):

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
