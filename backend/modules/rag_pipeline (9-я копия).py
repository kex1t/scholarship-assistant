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
        """Извлечение информации о студентах из текста документа."""
        if not self.model_name:
            print("❌ Модель не выбрана.")
            return []

        prompt = f"""Ты — система извлечения данных. Твоя задача — найти в тексте ВСЕ упоминания студентов и вывести их в виде **строгого JSON-массива**.

        ЖЁСТКИЕ ПРАВИЛА:
        - В ответе ДОЛЖЕН быть ТОЛЬКО JSON-массив, без пояснений, без вступлений, без заголовков, без markdown (```json ... ``` запрещены).
        - Формат каждого объекта строго фиксированный:
        {{
            "full_name": "ФИО студента",
            "group": "название группы",
            "course": число,
            "student_id": "номер студенческого (если есть, иначе пустая строка)",
            "social_status": "сирота/инвалид/малоимущий/нет (если не указано — 'нет')",
            "average_grade": число (средний балл, если есть, иначе 0.0)
        }}
        - Если данных нет — верни пустой массив: []

        ПРИМЕРЫ:

        Текст:
        "Студент: Иванов Петр Сергеевич, группа ИВТ-421, 4 курс, студенческий билет 221-001, оценки: 5,4,5, средний балл 4.6"
        Ответ:
        [{{"full_name": "Иванов Петр Сергеевич", "group": "ИВТ-421", "course": 4, "student_id": "221-001", "social_status": "нет", "average_grade": 4.6}}]

        Текст:
        "Петрова Анна Викторовна, ИВТ-422, 4 курс, отличница, средний балл 5.0"
        Ответ:
        [{{"full_name": "Петрова Анна Викторовна", "group": "ИВТ-422", "course": 4, "student_id": "", "social_status": "нет", "average_grade": 5.0}}]

        Текст:
        "Сидоров Алексей Иванович, ИВТ-423, 3 курс, студенческий 221-089, социальный статус: сирота, средний балл 3.4"
        Ответ:
        [{{"full_name": "Сидоров Алексей Иванович", "group": "ИВТ-423", "course": 3, "student_id": "221-089", "social_status": "сирота", "average_grade": 3.4}}]

        ТЕПЕРЬ ТВОЯ ОЧЕРЕДЬ. Извлеки данные из этого текста:

        {document_text[:2000]}

        Твой ответ (ТОЛЬКО JSON, без ничего другого):
        """
        try:
            response = ollama.chat(
                model=self.model_name,
                messages=[{"role": "user", "content": prompt}],
                options={"temperature": 0.05, "max_tokens": 800}
            )
            content = response['message']['content'].strip()

            # Удаляем возможные обрамления ```json ... ```
            content = re.sub(r'^```json\s*', '', content)
            content = re.sub(r'\s*```$', '', content)

            # Пытаемся распарсить JSON
            facts = []
            try:
                facts = json.loads(content)
            except json.JSONDecodeError:
                # Если не получилось, ищем JSON-массив с помощью regex
                import re
                match = re.search(r'\[\s*\{.*\}\s*\]', content, re.DOTALL)
                if match:
                    try:
                        facts = json.loads(match.group())
                    except:
                        print("❌ Regex нашёл, но JSON не парсится")
                        return []
                else:
                    # Ничего не нашли
                    print(f"❌ Не удалось извлечь JSON. Ответ LLM:\n{content[:200]}")
                    return []

            if isinstance(facts, dict):
                facts = [facts]

            # Нормализация ключей
            normalized_facts = []
            for fact in facts:
                normalized = {}
                # Сопоставление ключей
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
                # Если нет full_name — пропускаем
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

      # ---------- Генерация SPARQL (SELECT и UPDATE) ----------
    def natural_language_to_sparql(self, question: str) -> str:
        """
        Генерирует SPARQL-запрос любого типа (SELECT / DELETE / INSERT / CLEAR)
        на основе вопроса пользователя. Возвращает ТОЛЬКО строку запроса.
        """
        if not self.model_name:
            print("❌ Модель не выбрана.")
            return ""

        sample_data = get_sample_data(self.fuseki_query_endpoint, limit=3)

        prompt = f"""Ты — SPARQL-генератор. Твоя задача — по вопросу на русском языке составить **корректный SPARQL запрос**.
Запрос может быть **SELECT** (чтение) или **UPDATE** (DELETE/INSERT/CLEAR) — определи тип по вопросу.

{'-' * 60}
ДОСТУПНАЯ ОНТОЛОГИЯ (префикс `:` = <http://www.semanticweb.org/scholarship/ontology#>):
{self.schema_description}
{'-' * 60}

ПРИМЕРЫ ДАННЫХ В ХРАНИЛИЩЕ (несколько экземпляров):
{sample_data}
{'-' * 60}

ЖЁСТКИЕ ПРАВИЛА (НАРУШЕНИЕ НЕДОПУСТИМО):
1. **Всегда** начинай с `PREFIX : <http://www.semanticweb.org/scholarship/ontology#>`.
2. **НИКОГДА** не используй явные типы данных (`^^xsd:...`, `^^rdf:...`).  
   Вместо `"5"^^xsd:integer` пиши просто `"5"`.
3. Если вопрос подразумевает **чтение** (показать, найти, сколько, список, выгрузить, выведи, дубликаты, повторы) → генерируй **SELECT**.
4. Если вопрос подразумевает **изменение** (удалить, добавить, исправить, очистить, обновить, удали дубликаты) → генерируй **UPDATE** (DELETE/INSERT/CLEAR).
5. Для DELETE используй `DELETE WHERE {{ ... }}` или `DELETE {{ ... }} WHERE {{ ... }}`.
6. Для INSERT используй `INSERT DATA {{ ... }}`.
7. **⚠️ ВАЖНО: Твой ответ должен содержать ТОЛЬКО SPARQL запрос.**
   - **ЗАПРЕЩЕНЫ** любые пояснения, комментарии, вступительные фразы, обрамления ```, обёртки `sparql`.
   - Ответ должен начинаться с `PREFIX :` или `SELECT` или `DELETE` или `INSERT` или `CLEAR`.
   - Никаких русских слов, никаких дополнительных символов ДО запроса.
8. Если запрос невозможно составить из-за отсутствия нужных свойств/классов — верни ровно одну строку: `# Вопрос выходит за пределы текущей онтологии.`

ПРИМЕРЫ (ВХОД → ВЫХОД):

--- ЧТЕНИЕ (SELECT) ---
Вопрос: Покажи всех студентов
ВЫХОД:
PREFIX : <http://www.semanticweb.org/scholarship/ontology#>
SELECT ?student ?fullName ?groupName ?course
WHERE {{
    ?student a :Student .
    ?student :fullName ?fullName .
    ?student :groupName ?groupName .
    OPTIONAL {{ ?student :course ?course . }}
}}

Вопрос: Студенты со средним баллом выше 4.5
ВЫХОД:
PREFIX : <http://www.semanticweb.org/scholarship/ontology#>
SELECT ?student ?fullName ?averageGrade
WHERE {{
    ?student a :Student .
    ?student :fullName ?fullName .
    ?student :averageGrade ?averageGrade .
    FILTER(?averageGrade > 4.5)
}}

Вопрос: Найди дубликаты студентов (одинаковые ФИО и группа)
ВЫХОД:
PREFIX : <http://www.semanticweb.org/scholarship/ontology#>
SELECT ?s1 ?fullName ?groupName ?s2
WHERE {{
    ?s1 a :Student ; :fullName ?fullName ; :groupName ?groupName .
    ?s2 a :Student ; :fullName ?fullName ; :groupName ?groupName .
    FILTER(str(?s1) < str(?s2))
}}

--- УДАЛЕНИЕ (DELETE) ---
Вопрос: Удали студента с ID 221-001
ВЫХОД:
PREFIX : <http://www.semanticweb.org/scholarship/ontology#>
DELETE WHERE {{
    ?student :studentId "221-001" .
    ?student ?p ?o .
}}

Вопрос: Удали всех студентов из группы ИВТ-421
ВЫХОД:
PREFIX : <http://www.semanticweb.org/scholarship/ontology#>
DELETE WHERE {{
    ?student a :Student .
    ?student :groupName "ИВТ-421" .
    ?student ?p ?o .
}}

--- ДОБАВЛЕНИЕ (INSERT) ---
Вопрос: Добавь нового студента: Иванов Иван Иванович, группа ИВТ-431, курс 2
ВЫХОД:
PREFIX : <http://www.semanticweb.org/scholarship/ontology#>
INSERT DATA {{
    :student_new a :Student ;
        :fullName "Иванов Иван Иванович" ;
        :groupName "ИВТ-431" ;
        :course 2 .
}}

--- УДАЛЕНИЕ ДУБЛИКАТОВ (сложный DELETE) ---
Вопрос: Удали дубликаты студентов (оставь только одного с минимальным URI)
ВЫХОД:
PREFIX : <http://www.semanticweb.org/scholarship/ontology#>
DELETE {{
    ?dup ?p ?o .
}}
WHERE {{
    ?dup a :Student .
    ?dup :fullName ?name .
    ?dup :groupName ?group .
    FILTER EXISTS {{
        ?good a :Student .
        ?good :fullName ?name .
        ?good :groupName ?group .
        FILTER(str(?good) < str(?dup))
    }}
    ?dup ?p ?o .
}}

--- ОЧИСТКА (CLEAR) ---
Вопрос: Удали всех студентов
ВЫХОД:
PREFIX : <http://www.semanticweb.org/scholarship/ontology#>
DELETE WHERE {{
    ?student a :Student .
    ?student ?p ?o .
}}

--- ПОЛУЧЕНИЕ ВСЕХ ДАННЫХ ---
Вопрос: Покажи все данные в хранилище
ВЫХОД:
PREFIX : <http://www.semanticweb.org/scholarship/ontology#>
SELECT * WHERE {{ ?s ?p ?o }} LIMIT 10

ТЕПЕРЬ ТВОЯ ОЧЕРЕДЬ. Сгенерируй SPARQL-запрос для вопроса:
{question}

Твой ответ (ТОЛЬКО SPARQL, без пояснений и обрамлений):
"""
        try:
            response = ollama.chat(
                model=self.model_name,
                messages=[{"role": "user", "content": prompt}],
                options={"temperature": 0.05, "max_tokens": 600}  # понизим температуру для строгости
            )

            raw = response['message']['content'].strip()
            
            # ---- ЖЁСТКАЯ ПОСТОБРАБОТКА ----
            # 1. Удаляем всё, что идёт до первого 'PREFIX', 'SELECT', 'DELETE', 'INSERT', 'CLEAR'
            import re
            match = re.search(r'(PREFIX\s+:.*?(?:SELECT|DELETE|INSERT|CLEAR).*?WHERE.*?})', raw, re.DOTALL)
            if not match:
                # Если не нашли полный запрос, пробуем просто первое вхождение ключевого слова
                for kw in ['PREFIX', 'SELECT', 'DELETE', 'INSERT', 'CLEAR']:
                    if kw in raw:
                        start = raw.index(kw)
                        raw = raw[start:]
                        break
            
            # 2. Убираем обрамления ```sparql и ```
            raw = re.sub(r'^```sparql\s*', '', raw)
            raw = re.sub(r'\s*```$', '', raw)
            
            # 3. Убираем случайные `^^xsd:...`
            raw = re.sub(r'\^\^xsd:[a-zA-Z]+', '', raw)
            
            # 4. Убираем лишние пустые строки
            raw = re.sub(r'\n\s*\n', '\n', raw)
            
            # 5. Если всё ещё нет PREFIX — добавим
            if 'PREFIX :' not in raw:
                raw = 'PREFIX : <http://www.semanticweb.org/scholarship/ontology#>\n' + raw
            
            print(f"🔍 Сгенерирован SPARQL запрос:\n{raw}")
            return raw

        except Exception as e:
            print(f"❌ Ошибка генерации SPARQL: {e}")
            return ""❌ Не удалось извлечь JSON из ответа LLM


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
