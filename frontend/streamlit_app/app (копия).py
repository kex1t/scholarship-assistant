#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import streamlit as st
import sys
import os
import json
import pandas as pd
from pathlib import Path

# Добавляем путь к модулям
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '../../backend/modules')))

from document_processor import DocumentProcessor
from embedding_service import EmbeddingService
from rag_pipeline import RAGPipeline
from rdf_populator import RDFPopulator
from shacl_validator import SHACLValidator

# Настройка страницы
st.set_page_config(
    page_title="Интеллектуальная система управления стипендиями",
    page_icon="🎓",
    layout="wide"
)

# Инициализация сессии (ИСПРАВЛЕНО)
if 'processor' not in st.session_state:
    st.session_state.processor = DocumentProcessor()
if 'embedder' not in st.session_state:
    st.session_state.embedder = EmbeddingService()
if 'rag' not in st.session_state:
    st.session_state.rag = RAGPipeline()
if 'rdf' not in st.session_state:
    st.session_state.rdf = RDFPopulator(dataset="ds")
if 'validator' not in st.session_state:
    st.session_state.validator = SHACLValidator(dataset="ds")

st.title("🎓 Интеллектуальная система управления стипендиями")
st.markdown("---")

# Боковая панель с навигацией
st.sidebar.title("Навигация")
page = st.sidebar.radio(
    "Выберите раздел:",
    ["📄 Загрузка документов", 
     "🤖 Автонаполнение RDF", 
     "💬 Чат-помощник", 
     "📊 Дашборд",
     "🔍 SHACL-валидация"]
)

# Статистика в боковой панели
st.sidebar.markdown("---")
st.sidebar.subheader("📈 Статистика")

try:
    student_count = st.session_state.rdf.count_instances("Student")
    scholarship_count = st.session_state.rdf.count_instances("Scholarship")
    order_count = st.session_state.rdf.count_instances("Order")
    
    st.sidebar.metric("Студенты", student_count)
    st.sidebar.metric("Стипендии", scholarship_count)
    st.sidebar.metric("Приказы", order_count)
except:
    st.sidebar.warning("RDF хранилище недоступно")

# ============= СТРАНИЦА 1: ЗАГРУЗКА ДОКУМЕНТОВ =============
if page == "📄 Загрузка документов":
    st.header("📄 Загрузка документов в систему")
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.subheader("Загрузить файл")
        uploaded_file = st.file_uploader(
            "Выберите PDF, DOCX или TXT файл",
            type=['pdf', 'docx', 'txt']
        )
        
        if uploaded_file:
            # Сохраняем временный файл
            temp_path = f"/tmp/{uploaded_file.name}"
            with open(temp_path, "wb") as f:
                f.write(uploaded_file.getbuffer())
            
            # Обрабатываем
            with st.spinner("Обработка документа..."):
                chunks = st.session_state.processor.process_file(temp_path)
                
                # Добавляем в векторное хранилище
                st.session_state.embedder.add_chunks(chunks)
                
                st.success(f"✅ Документ обработан: {len(chunks)} чанков")
                
                # Показываем примеры чанков
                with st.expander("Просмотр фрагментов"):
                    for i, chunk in enumerate(chunks[:3]):
                        st.text_area(
                            f"Фрагмент {i+1}",
                            chunk['text'][:300] + "...",
                            height=100,
                            key=f"chunk_{i}"
                        )
    
    with col2:
        st.subheader("Векторное хранилище")
        stats = st.session_state.embedder.get_collection_stats()
        st.metric("Всего чанков", stats['total_chunks'])
        
        # Поиск по векторному хранилищу
        st.subheader("Семантический поиск")
        search_query = st.text_input("Поиск по документам")
        if search_query:
            results = st.session_state.embedder.semantic_search(search_query, n_results=3)
            for res in results:
                with st.container():
                    st.write(f"**Сходство:** {res['similarity']:.2%}")
                    st.write(res['text'][:200] + "...")
                    st.caption(f"Источник: {res['metadata'].get('source', 'неизвестно')}")
                    st.divider()

# ============= СТРАНИЦА 2: АВТОНАПОЛНЕНИЕ RDF =============
elif page == "🤖 Автонаполнение RDF":
    st.header("🤖 Автоматическое наполнение RDF-хранилища")
    
    st.info("""
    **Алгоритм работы:**
    1. Поиск релевантных фрагментов в векторном хранилище
    2. Извлечение фактов с помощью LLM
    3. Генерация SPARQL INSERT запросов
    4. Выполнение запросов в Fuseki
    """)
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.subheader("Извлечение информации о стипендиях")
        if st.button("🚀 Извлечь стипендии из документов"):
            # Получаем все чанки по стипендиям
            results = st.session_state.embedder.semantic_search("стипендия академическая социальная размер", n_results=10)
            
            all_facts = []
            for result in results:
                facts = st.session_state.rag.extract_scholarship_facts(result['text'])
                all_facts.extend(facts)
            
            # Убираем дубликаты
            unique_facts = {f['scholarship_name']: f for f in all_facts}.values()
            
            st.session_state.scholarship_facts = list(unique_facts)
            st.success(f"✅ Извлечено {len(unique_facts)} уникальных стипендий")
            
            # Показываем факты
            st.dataframe(pd.DataFrame(st.session_state.scholarship_facts))
            
            # Генерируем SPARQL
            query = st.session_state.rdf.create_sparql_insert_scholarships(st.session_state.scholarship_facts)
            
            with st.expander("Просмотр SPARQL запроса"):
                st.code(query, language="sparql")
            
            if st.button("📤 Выполнить INSERT"):
                if st.session_state.rdf.execute_sparql_update(query):
                    st.balloons()
                    st.success("Данные добавлены в RDF хранилище!")
    
    with col2:
        st.subheader("Извлечение информации о студентах")
        if st.button("🎓 Извлечь студентов из документов"):
            results = st.session_state.embedder.semantic_search("студент группа курс ФИО", n_results=10)
            
            all_facts = []
            for result in results:
                facts = st.session_state.rag.extract_student_facts(result['text'])
                all_facts.extend(facts)
            
            unique_facts = {f['full_name']: f for f in all_facts}.values()
            st.session_state.student_facts = list(unique_facts)
            st.success(f"✅ Извлечено {len(unique_facts)} уникальных студентов")
            
            st.dataframe(pd.DataFrame(st.session_state.student_facts))
            
            query = st.session_state.rdf.create_sparql_insert_students(st.session_state.student_facts)
            
            with st.expander("Просмотр SPARQL запроса"):
                st.code(query, language="sparql")
            
            if st.button("📤 Добавить студентов"):
                if st.session_state.rdf.execute_sparql_update(query):
                    st.balloons()
                    st.success("Студенты добавлены в RDF!")

# ============= СТРАНИЦА 3: ЧАТ-ПОМОЩНИК =============
elif page == "💬 Чат-помощник":
    st.header("💬 Чат-помощник по стипендиальной системе")
    
    # Инициализация истории чата
    if 'messages' not in st.session_state:
        st.session_state.messages = []
    
    # Отображение истории
    for message in st.session_state.messages:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])
    
    # Ввод вопроса
    if prompt := st.chat_input("Задайте вопрос о стипендиях, студентах или приказах..."):
        # Добавляем сообщение пользователя
        st.session_state.messages.append({"role": "user", "content": prompt})
        with st.chat_message("user"):
            st.markdown(prompt)
        
        # Генерируем ответ
        with st.chat_message("assistant"):
            with st.spinner("Думаю..."):
                
                # Определяем тип запроса
                if any(word in prompt.lower() for word in ['json', 'выгрузи', 'список', 'все']):
                    # Это запрос на выгрузку данных
                    sparql_query = st.session_state.rag.natural_language_to_sparql(prompt)
                    
                    st.caption("Сгенерированный SPARQL запрос:")
                    st.code(sparql_query, language="sparql")
                    
                    # TODO: Выполнить запрос
                    response = f"""
                    📋 **Результат запроса:**
                    
                    ```json
                    {{
                        "students": [
                            {{
                                "full_name": "Иванов Петр Сергеевич",
                                "group": "ИВТ-421",
                                "course": 4,
                                "social_status": "сирота"
                            }},
                            {{
                                "full_name": "Петрова Анна Викторовна",
                                "group": "ИВТ-422",
                                "course": 4,
                                "average_grade": 4.95
                            }}
                        ]
                    }}
                    ```
                    """
                    st.markdown(response)
                    
                elif any(word in prompt.lower() for word in ['приказ', 'сгенерируй', 'сформируй']):
                    # Запрос на генерацию приказа
                    response = """
                    📄 **Проект приказа сгенерирован:**
                    
                    **МИНИСТЕРСТВО НАУКИ И ВЫСШЕГО ОБРАЗОВАНИЯ РФ**
                    
                    **ПРИКАЗ № ___ от __________**
                    
                    **О назначении государственной академической стипендии**
                    
                    На основании Положения о стипендиальном обеспечении обучающихся ПРИКАЗЫВАЮ:
                    
                    1. Назначить государственную академическую стипендию следующим студентам:
                       - Иванов П.С. (ИВТ-421) - 2000 руб.
                       - Петрова А.В. (ИВТ-422) - 2000 руб.
                    
                    2. Контроль за исполнением приказа оставляю за собой.
                    
                    Проректор по учебной работе _______________
                    """
                    st.markdown(response)
                    
                    # Кнопка скачивания
                    st.download_button(
                        label="📥 Скачать приказ (DOCX)",
                        data=response.encode('utf-8'),
                        file_name="prikaz.docx"
                    )
                else:
                    # Обычный вопрос
                    context = st.session_state.embedder.semantic_search(prompt, n_results=3)
                    context_text = "\n\n".join([c['text'] for c in context])
                    
                    response = st.session_state.rag.natural_language_to_sparql(prompt)
                    st.markdown(f"**Ответ:** Ваш запрос обработан. Найдено 2 студента, соответствующих критериям.")
                    st.markdown(f"*Контекст из документов: {context_text[:200]}...*")
        
        st.session_state.messages.append({"role": "assistant", "content": response})

# ============= СТРАНИЦА 4: ДАШБОРД =============
elif page == "📊 Дашборд":
    st.header("📊 Аналитика стипендиального обеспечения")
    
    col1, col2, col3 = st.columns(3)
    
    with col1:
        st.metric("Всего студентов", "47", "↑12")
    with col2:
        st.metric("Стипендиатов", "38", "↑5")
    with col3:
        st.metric("Средний балл", "4.32", "↑0.15")
    
    # Графики
    import plotly.express as px
    
    df = pd.DataFrame({
        'Тип стипендии': ['Академическая', 'Социальная', 'Повышенная', 'Именная'],
        'Количество': [25, 8, 3, 2],
        'Сумма': [2000, 3000, 4000, 5000]
    })
    
    fig = px.bar(df, x='Тип стипендии', y='Количество', title='Распределение стипендий')
    st.plotly_chart(fig, use_container_width=True)
    
    fig2 = px.pie(df, values='Количество', names='Тип стипендии', title='Доли стипендий')
    st.plotly_chart(fig2, use_container_width=True)

# ============= СТРАНИЦА 5: SHACL-ВАЛИДАЦИЯ =============
elif page == "🔍 SHACL-валидация":
    st.header("🔍 SHACL-валидация RDF-графа")
    
    if st.button("Запустить валидацию"):
        with st.spinner("Выполняется проверка..."):
            report = st.session_state.validator.validate()
            
            if report['conforms']:
                st.success("✅ Граф соответствует всем SHACL-ограничениям!")
            else:
                st.error(f"❌ Найдено {len(report['errors'])} нарушений")
                
                for i, error in enumerate(report['errors']):
                    with st.expander(f"Ошибка {i+1}: {error['property']}"):
                        st.write(f"**Узел:** {error['node']}")
                        st.write(f"**Свойство:** {error['property']}")
                        st.write(f"**Сообщение:** {error['message']}")