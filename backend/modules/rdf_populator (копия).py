#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import hashlib
import requests
from typing import List, Dict, Any
from SPARQLWrapper import SPARQLWrapper, JSON, POST, DIGEST
import uuid

class RDFPopulator:
    """Генерация и выполнение SPARQL INSERT запросов"""
    
    def __init__(self, fuseki_url="http://localhost:3030", dataset="ds"):
        self.update_endpoint = f"{fuseki_url}/{dataset}/update"
        self.query_endpoint = f"{fuseki_url}/{dataset}/query"
        
        self.sparql = SPARQLWrapper(self.update_endpoint)
        self.sparql.setMethod(POST)
        self.sparql.setReturnFormat(JSON)
    
    def generate_student_uri(self, full_name: str, group: str) -> str:
        """Генерация URI для студента"""
        base = "http://www.semanticweb.org/scholarship/ontology#student_"
        hash_str = hashlib.md5(f"{full_name}_{group}".encode()).hexdigest()[:8]
        return base + hash_str
    
    def generate_scholarship_uri(self, name: str) -> str:
        """Генерация URI для стипендии"""
        base = "http://www.semanticweb.org/scholarship/ontology#scholarship_"
        name_clean = name.lower().replace(' ', '_').replace('ё', 'е')[:20]
        return base + name_clean
    
    def generate_appointment_uri(self) -> str:
        """Генерация URI для назначения"""
        return f"http://www.semanticweb.org/scholarship/ontology#appointment_{uuid.uuid4().hex[:8]}"
    
    def generate_order_uri(self, order_number: str) -> str:
        """Генерация URI для приказа"""
        base = "http://www.semanticweb.org/scholarship/ontology#order_"
        return base + order_number.replace('/', '_').replace('-', '_')
    
    def create_sparql_insert_students(self, students: List[Dict[str, Any]]) -> str:
        """Создание SPARQL INSERT для студентов"""
        
        triples = []
        
        for student in students:
            uri = self.generate_student_uri(
                student.get('full_name', ''), 
                student.get('group', '')
            )
            
            triples.append(f"""
                {uri} a :Student ;
                    :fullName "{student.get('full_name', '')}" ;
                    :groupName "{student.get('group', '')}" ;
                    :course {student.get('course', 1)} .
            """)
            
            if student.get('student_id'):
                triples.append(f"{uri} :studentId \"{student['student_id']}\" .")
            
            if student.get('social_status') and student['social_status'] != 'нет':
                triples.append(f"{uri} :hasSocialStatus \"{student['social_status']}\" .")
            
            if student.get('average_grade'):
                triples.append(f"{uri} :averageGrade {student['average_grade']} .")
        
        query = f"""
        PREFIX : <http://www.semanticweb.org/scholarship/ontology#>
        
        INSERT DATA {{
            {' '.join(triples)}
        }}
        """
        
        return query
    
    def create_sparql_insert_scholarships(self, scholarships: List[Dict[str, Any]]) -> str:
        """Создание SPARQL INSERT для стипендий"""
        
        triples = []
        
        for sch in scholarships:
            uri = self.generate_scholarship_uri(sch.get('scholarship_name', ''))
            
            triples.append(f"""
                {uri} a :Scholarship ;
                    :scholarshipName "{sch.get('scholarship_name', '')}" ;
                    :amount {sch.get('amount', 0)} .
            """)
        
        query = f"""
        PREFIX : <http://www.semanticweb.org/scholarship/ontology#>
        
        INSERT DATA {{
            {' '.join(triples)}
        }}
        """
        
        return query
    
    def execute_sparql_update(self, query: str) -> bool:
        """Выполнение SPARQL UPDATE запроса"""
        
        try:
            self.sparql.setQuery(query)
            self.sparql.query()
            print("✅ SPARQL UPDATE выполнен успешно")
            return True
        except Exception as e:
            print(f"❌ Ошибка выполнения SPARQL: {e}")
            return False
    
    def count_instances(self, class_name: str) -> int:
        """Подсчет экземпляров класса"""
        
        query = f"""
        PREFIX : <http://www.semanticweb.org/scholarship/ontology#>
        
        SELECT (COUNT(DISTINCT ?s) AS ?count)
        WHERE {{
            ?s a :{class_name} .
        }}
        """
        
        sparql_query = SPARQLWrapper(self.query_endpoint)
        sparql_query.setQuery(query)
        sparql_query.setReturnFormat(JSON)
        
        try:
            results = sparql_query.query().convert()
            count = results['results']['bindings'][0]['count']['value']
            return int(count)
        except Exception as e:
            print(f"❌ Ошибка подсчета {class_name}: {e}")
            return 0
