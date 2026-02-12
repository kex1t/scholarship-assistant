#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import hashlib
import uuid
from typing import List, Dict, Any
from SPARQLWrapper import SPARQLWrapper, JSON, POST, GET

class RDFPopulator:
    """Генерация и выполнение SPARQL INSERT и SELECT запросов"""

    def __init__(self, fuseki_url="http://localhost:3030", dataset="ds", user="admin", password="admin123"):
    	self.update_endpoint = f"{fuseki_url}/{dataset}/update"
    	self.query_endpoint = f"{fuseki_url}/{dataset}/query"

    # Клиент для UPDATE — с аутентификацией
    	self.sparql_update = SPARQLWrapper(self.update_endpoint)
    	self.sparql_update.setCredentials(user, password)  # <-- ДОБАВЛЕНО
    	self.sparql_update.setMethod(POST)
    	self.sparql_update.setReturnFormat(JSON)

    # Клиент для SELECT — тоже добавим (на всякий случай)
    	self.sparql_query = SPARQLWrapper(self.query_endpoint)
    	self.sparql_query.setCredentials(user, password)   # <-- ДОБАВЛЕНО
    	self.sparql_query.setMethod(GET)
    	self.sparql_query.setReturnFormat(JSON)

    # ---------- Вспомогательные методы ----------
    def _escape_sparql(self, s: str) -> str:
        """Экранирование кавычек и обратных слешей для SPARQL-строк"""
        return s.replace('\\', '\\\\').replace('"', '\\"').replace('\n', '\\n')

    def generate_student_uri(self, full_name: str, group: str) -> str:
        base = "http://www.semanticweb.org/scholarship/ontology#student_"
        hash_str = hashlib.md5(f"{full_name}_{group}".encode()).hexdigest()[:8]
        return base + hash_str

    def generate_scholarship_uri(self, name: str) -> str:
        base = "http://www.semanticweb.org/scholarship/ontology#scholarship_"
        name_clean = name.lower().replace(' ', '_').replace('ё', 'е')[:20]
        return base + name_clean

    def generate_appointment_uri(self) -> str:
        return f"http://www.semanticweb.org/scholarship/ontology#appointment_{uuid.uuid4().hex[:8]}"

    def generate_order_uri(self, order_number: str) -> str:
        base = "http://www.semanticweb.org/scholarship/ontology#order_"
        return base + order_number.replace('/', '_').replace('-', '_')

    # ---------- Формирование INSERT ----------
    def create_sparql_insert_students(self, students: List[Dict[str, Any]]) -> str:
        triples = []
        for student in students:
            full_name = student.get('full_name', '').strip()
            # Пропускаем записи с пустым ФИО
            if not full_name:
                continue

            uri = self.generate_student_uri(full_name, student.get('group', ''))
            full_name_esc = self._escape_sparql(full_name)
            group_esc = self._escape_sparql(student.get('group', ''))

            # Основной триплет (URI в < >)
            triples.append(f"""
                <{uri}> a :Student ;
                    :fullName "{full_name_esc}" ;
                    :groupName "{group_esc}" ;
                    :course {student.get('course', 1)} .
            """)

            # Опциональные свойства
            if student.get('student_id'):
                sid = self._escape_sparql(student['student_id'])
                triples.append(f"<{uri}> :studentId \"{sid}\" .")

            if student.get('social_status') and student['social_status'] != 'нет':
                status = self._escape_sparql(student['social_status'])
                triples.append(f"<{uri}> :hasSocialStatus \"{status}\" .")

            if student.get('average_grade'):
                triples.append(f"<{uri}> :averageGrade {student['average_grade']} .")

        if not triples:
            return ""

        query = f"""
        PREFIX : <http://www.semanticweb.org/scholarship/ontology#>
        INSERT DATA {{
            {' '.join(triples)}
        }}
        """
        return query

    def create_sparql_insert_scholarships(self, scholarships: List[Dict[str, Any]]) -> str:
        triples = []
        for sch in scholarships:
            name = sch.get('scholarship_name', '').strip()
            if not name:
                continue

            uri = self.generate_scholarship_uri(name)
            name_esc = self._escape_sparql(name)

            triples.append(f"""
                <{uri}> a :Scholarship ;
                    :scholarshipName "{name_esc}" ;
                    :amount {sch.get('amount', 0)} .
            """)

        if not triples:
            return ""

        query = f"""
        PREFIX : <http://www.semanticweb.org/scholarship/ontology#>
        INSERT DATA {{
            {' '.join(triples)}
        }}
        """
        return query

    # ---------- Выполнение запросов ----------
    def execute_sparql_update(self, query: str) -> bool:
        """Выполнение SPARQL UPDATE с детальной диагностикой"""
        import traceback

        if not query.strip():
            print("⚠️ Пустой SPARQL-запрос, ничего не делаем.")
            return False

        print("\n" + "=" * 60)
        print("🔵 ОТПРАВКА SPARQL UPDATE")
        print(f"📌 Эндпоинт: {self.update_endpoint}")
        print(f"📝 Запрос (первые 500 символов):\n{query[:500]}...")
        print("=" * 60)

        try:
            self.sparql_update.setQuery(query)
            response = self.sparql_update.query()

            # Пытаемся прочитать ответ
            raw_response = response.response.read()
            print(f"📥 Код ответа: {response.response.status}")
            print(f"📥 Тело ответа (первые 500): {raw_response[:500]}...")

            print("✅ SPARQL UPDATE выполнен успешно")
            return True
        except Exception as e:
            print(f"❌ ОШИБКА ВЫПОЛНЕНИЯ SPARQL UPDATE: {e}")
            traceback.print_exc()
            return False

    def execute_sparql_select(self, query: str) -> List[Dict[str, Any]]:
        """Выполнение SPARQL SELECT запроса"""
        try:
            self.sparql_query.setQuery(query)
            results = self.sparql_query.query().convert()
            bindings = results['results']['bindings']
            print(f"✅ SPARQL SELECT выполнено, получено {len(bindings)} записей")
            return bindings
        except Exception as e:
            print(f"❌ Ошибка выполнения SPARQL SELECT: {e}")
            return []

    def count_instances(self, class_name: str) -> int:
        """Подсчет экземпляров класса"""
        query = f"""
        PREFIX : <http://www.semanticweb.org/scholarship/ontology#>
        SELECT (COUNT(DISTINCT ?s) AS ?count)
        WHERE {{
            ?s a :{class_name} .
        }}
        """
        try:
            self.sparql_query.setQuery(query)
            results = self.sparql_query.query().convert()
            count = results['results']['bindings'][0]['count']['value']
            return int(count)
        except Exception as e:
            print(f"❌ Ошибка подсчета {class_name}: {e}")
            return 0
