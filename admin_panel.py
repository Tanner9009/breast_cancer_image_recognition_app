"""
Admin Panel for Breast Cancer Detection System
Administrative interface for managing users and viewing system statistics
"""

import streamlit as st
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from datetime import datetime, timedelta
import sqlite3
from auth_system import get_database, get_auth_manager

def admin_login():
    """Admin login interface"""
    st.markdown("### 🔐 Admin Login")
    
    # Simple admin credentials (in production, use proper authentication)
    admin_username = st.text_input("Admin Username")
    admin_password = st.text_input("Admin Password", type="password")
    
    if st.button("Login as Admin"):
        if admin_username == "admin" and admin_password == "admin123":
            st.session_state.admin_logged_in = True
            st.success("Admin login successful!")
            st.rerun()
        else:
            st.error("Invalid admin credentials")

def admin_dashboard():
    """Main admin dashboard"""
    db = get_database()
    
    st.markdown("# 🛠️ Admin Dashboard")
    
    # Logout button
    if st.button("🚪 Admin Logout"):
        st.session_state.admin_logged_in = False
        st.rerun()
    
    # Tabs for different admin functions
    tab1, tab2, tab3, tab4 = st.tabs(["📊 System Stats", "👥 User Management", "📈 Analytics", "🔧 System Settings"])
    
    with tab1:
        show_system_statistics(db)
    
    with tab2:
        show_user_management(db)
    
    with tab3:
        show_analytics(db)
    
    with tab4:
        show_system_settings(db)

def show_system_statistics(db):
    """Display system statistics"""
    st.markdown("## 📊 System Statistics")
    
    conn = db.db_path
    import sqlite3
    
    conn = sqlite3.connect(db.db_path)
    cursor = conn.cursor()
    
    # Get basic statistics
    cursor.execute("SELECT COUNT(*) FROM users")
    total_users = cursor.fetchone()[0]
    
    cursor.execute("SELECT COUNT(*) FROM analysis_results")
    total_analyses = cursor.fetchone()[0]
    
    cursor.execute("SELECT COUNT(*) FROM analysis_results WHERE has_malignant = 1")
    high_risk_analyses = cursor.fetchone()[0]
    
    cursor.execute("SELECT COUNT(*) FROM analysis_results WHERE analysis_date >= datetime('now', '-7 days')")
    weekly_analyses = cursor.fetchone()[0]
    
    cursor.execute("SELECT COUNT(*) FROM analysis_results WHERE analysis_date >= datetime('now', '-1 day')")
    daily_analyses = cursor.fetchone()[0]
    
    conn.close()
    
    # Display metrics
    col1, col2, col3, col4, col5 = st.columns(5)
    
    with col1:
        st.metric("Total Users", total_users)
    
    with col2:
        st.metric("Total Analyses", total_analyses)
    
    with col3:
        st.metric("High Risk Detections", high_risk_analyses)
    
    with col4:
        st.metric("Weekly Analyses", weekly_analyses)
    
    with col5:
        st.metric("Daily Analyses", daily_analyses)
    
    # Recent activity
    st.markdown("### 📈 Recent Activity")
    
    conn = sqlite3.connect(db.db_path)
    
    # Recent analyses
    recent_analyses = pd.read_sql_query("""
        SELECT u.username, ar.analysis_date, ar.image_name, ar.risk_level, ar.has_malignant
        FROM analysis_results ar
        JOIN users u ON ar.user_id = u.id
        ORDER BY ar.analysis_date DESC
        LIMIT 10
    """, conn)
    
    if not recent_analyses.empty:
        recent_analyses['analysis_date'] = pd.to_datetime(recent_analyses['analysis_date']).dt.strftime('%Y-%m-%d %H:%M')
        st.dataframe(recent_analyses, use_container_width=True)
    else:
        st.info("No recent analyses found")
    
    conn.close()

def show_user_management(db):
    """User management interface"""
    st.markdown("## 👥 User Management")
    
    conn = sqlite3.connect(db.db_path)
    
    # Get all users
    users_df = pd.read_sql_query("""
        SELECT id, username, email, full_name, user_type, registration_date, last_login, is_active
        FROM users
        ORDER BY registration_date DESC
    """, conn)
    
    if not users_df.empty:
        # Format dates
        users_df['registration_date'] = pd.to_datetime(users_df['registration_date']).dt.strftime('%Y-%m-%d %H:%M')
        users_df['last_login'] = pd.to_datetime(users_df['last_login']).dt.strftime('%Y-%m-%d %H:%M')
        users_df['last_login'] = users_df['last_login'].fillna('Never')
        
        # Display users table
        st.dataframe(users_df, use_container_width=True)
        
        # User actions
        st.markdown("### User Actions")
        
        col1, col2 = st.columns(2)
        
        with col1:
            # Deactivate user
            user_to_deactivate = st.selectbox("Select user to deactivate", users_df['username'].tolist())
            if st.button("Deactivate User"):
                cursor = conn.cursor()
                cursor.execute("UPDATE users SET is_active = 0 WHERE username = ?", (user_to_deactivate,))
                conn.commit()
                st.success(f"User {user_to_deactivate} deactivated")
                st.rerun()
        
        with col2:
            # Change user type
            user_to_change = st.selectbox("Select user to change type", users_df['username'].tolist())
            new_type = st.selectbox("New user type", ["patient", "doctor", "researcher"])
            if st.button("Change User Type"):
                cursor = conn.cursor()
                cursor.execute("UPDATE users SET user_type = ? WHERE username = ?", (new_type, user_to_change))
                conn.commit()
                st.success(f"User {user_to_change} type changed to {new_type}")
                st.rerun()
    else:
        st.info("No users found")
    
    conn.close()

def show_analytics(db):
    """Analytics and reporting"""
    st.markdown("## 📈 Analytics & Reports")
    
    conn = sqlite3.connect(db.db_path)
    
    # User registration over time
    st.markdown("### User Registration Trends")
    
    registration_data = pd.read_sql_query("""
        SELECT DATE(registration_date) as date, COUNT(*) as registrations
        FROM users
        GROUP BY DATE(registration_date)
        ORDER BY date
    """, conn)
    
    if not registration_data.empty:
        fig = px.line(registration_data, x='date', y='registrations', title='Daily User Registrations')
        st.plotly_chart(fig, use_container_width=True)
    
    # Analysis trends
    st.markdown("### Analysis Trends")
    
    analysis_data = pd.read_sql_query("""
        SELECT DATE(analysis_date) as date, COUNT(*) as analyses,
               SUM(CASE WHEN has_malignant = 1 THEN 1 ELSE 0 END) as high_risk
        FROM analysis_results
        GROUP BY DATE(analysis_date)
        ORDER BY date
    """, conn)
    
    if not analysis_data.empty:
        fig = go.Figure()
        fig.add_trace(go.Scatter(x=analysis_data['date'], y=analysis_data['analyses'], 
                                mode='lines+markers', name='Total Analyses'))
        fig.add_trace(go.Scatter(x=analysis_data['date'], y=analysis_data['high_risk'], 
                                mode='lines+markers', name='High Risk Detections'))
        fig.update_layout(title='Daily Analysis Trends', xaxis_title='Date', yaxis_title='Count')
        st.plotly_chart(fig, use_container_width=True)
    
    # Risk level distribution
    st.markdown("### Risk Level Distribution")
    
    risk_data = pd.read_sql_query("""
        SELECT risk_level, COUNT(*) as count
        FROM analysis_results
        GROUP BY risk_level
    """, conn)
    
    if not risk_data.empty:
        fig = px.pie(risk_data, values='count', names='risk_level', title='Risk Level Distribution')
        st.plotly_chart(fig, use_container_width=True)
    
    # User type analysis
    st.markdown("### User Type Distribution")
    
    user_type_data = pd.read_sql_query("""
        SELECT user_type, COUNT(*) as count
        FROM users
        WHERE is_active = 1
        GROUP BY user_type
    """, conn)
    
    if not user_type_data.empty:
        fig = px.bar(user_type_data, x='user_type', y='count', title='Active Users by Type')
        st.plotly_chart(fig, use_container_width=True)
    
    conn.close()

def show_system_settings(db):
    """System settings and configuration"""
    st.markdown("## 🔧 System Settings")
    
    # Database management
    st.markdown("### Database Management")
    
    col1, col2 = st.columns(2)
    
    with col1:
        if st.button("🗑️ Clear Old Sessions"):
            conn = sqlite3.connect(db.db_path)
            cursor = conn.cursor()
            cursor.execute("DELETE FROM user_sessions WHERE expires_at < datetime('now')")
            deleted = cursor.rowcount
            conn.commit()
            conn.close()
            st.success(f"Cleared {deleted} expired sessions")
    
    with col2:
        if st.button("📊 Database Statistics"):
            conn = sqlite3.connect(db.db_path)
            cursor = conn.cursor()
            
            # Get table sizes
            tables = ['users', 'analysis_results', 'user_sessions']
            stats = {}
            
            for table in tables:
                cursor.execute(f"SELECT COUNT(*) FROM {table}")
                stats[table] = cursor.fetchone()[0]
            
            conn.close()
            
            st.json(stats)
    
    # System maintenance
    st.markdown("### System Maintenance")
    
    if st.button("🔄 Restart Application"):
        st.warning("Application restart would require manual intervention")
    
    # Export data
    st.markdown("### Data Export")
    
    if st.button("📥 Export User Data"):
        conn = sqlite3.connect(db.db_path)
        users_export = pd.read_sql_query("SELECT * FROM users", conn)
        conn.close()
        
        csv = users_export.to_csv(index=False)
        st.download_button(
            label="Download Users CSV",
            data=csv,
            file_name=f"users_export_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv",
            mime="text/csv"
        )
    
    if st.button("📥 Export Analysis Data"):
        conn = sqlite3.connect(db.db_path)
        analysis_export = pd.read_sql_query("SELECT * FROM analysis_results", conn)
        conn.close()
        
        csv = analysis_export.to_csv(index=False)
        st.download_button(
            label="Download Analysis CSV",
            data=csv,
            file_name=f"analysis_export_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv",
            mime="text/csv"
        )

def main():
    """Main admin application"""
    st.set_page_config(
        page_title="Admin Panel - Breast Cancer Detection",
        page_icon="🛠️",
        layout="wide"
    )
    
    # Check admin login
    if not st.session_state.get('admin_logged_in', False):
        admin_login()
    else:
        admin_dashboard()

if __name__ == "__main__":
    main()
