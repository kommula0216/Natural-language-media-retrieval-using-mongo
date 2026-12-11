import streamlit as st
from engine import connect, Encoder, store, search, reindex, ocr_ready
st.set_page_config(page_title='MediaSearch AI',page_icon='🔎',layout='wide')
st.title('MediaSearch AI')
st.caption('Natural language multimedia retrieval • MongoDB GridFS')
@st.cache_resource
def database(): return connect()
@st.cache_resource
def model(): return Encoder()
try: db,fs=database()
except Exception as e: st.error(f'MongoDB connection failed: {e}'); st.stop()
a,b,c=st.columns(3)
a.metric('Images',db.media_metadata.count_documents({'media_type':'image'})); b.metric('Videos',db.media_metadata.count_documents({'media_type':'video'})); c.metric('Media payload (MiB)',round(sum(x['file_size'] for x in db.media_metadata.find({}, {'file_size':1}))/1048576,2))
with st.expander('Upgrade existing library — OCR indexing',expanded=db.media_metadata.count_documents({'search_version':{'$ne':2}})>0):
    pending=db.media_metadata.count_documents({'search_version':{'$ne':2}})
    st.write(f'{pending} files need text indexing. Original files are preserved.')
    if st.button('Index existing files',disabled=not pending):
        bar=st.progress(0)
        try:
            errors=reindex(db,fs,lambda i,n:bar.progress(i/max(n,1)))
            if errors: st.error('\n'.join(errors))
            else: st.success('Indexing complete. Search is ready.')
        except Exception as e: st.error(str(e))
u,s,p=st.tabs(['Upload media','Search library','Performance'])
with u:
    files=st.file_uploader('Choose images or MP4 videos',type=['jpg','jpeg','png','mp4'],accept_multiple_files=True)
    description=st.text_input('Optional description / tags (applies to selected files)')
    if st.button('Store in MongoDB',disabled=not files):
        for f in files:
            try:
                with st.spinner('Extracting features and storing '+f.name): store(db,fs,model(),f.getvalue(),f.name,'video' if f.name.lower().endswith('.mp4') else 'image',description)
                st.success('Stored '+f.name)
            except Exception as e: st.error(f'{f.name}: {e}')
with s:
    query=st.text_input('Describe what you want to find',placeholder='Show me images of red cars')
    kind=st.selectbox('Media type',['All','image','video']); mode=st.radio('Search method',['Hybrid','Semantic','Metadata'],horizontal=True)
    limit=st.slider('Maximum results',1,20,5)
    if st.button('Search'):
        st.session_state.pop('results',None)
        try:
            results,ms=search(db,model() if mode!='Metadata' and query.strip() else None,query,mode,limit,None if kind=='All' else kind)
            st.session_state['results']=[(score,d['_id']) for score,d in results]; st.session_state['ms']=ms
        except Exception as e: st.error(str(e))
    if 'results' in st.session_state:
        st.caption(f"Search time: {st.session_state['ms']:.2f} ms (excludes file download and model loading)")
        if not st.session_state['results']: st.info('No matching media found. Check your query or finish OCR indexing.')
        cols=st.columns(2)
        for i,(score,oid) in enumerate(st.session_state['results']):
            d=db.media_metadata.find_one({'_id':oid})
            if not d: continue
            with cols[i%2]:
                try: data=fs.get(d['gridfs_id']).read()
                except Exception as e: st.error(str(e)); continue
                st.subheader(d['filename']); st.caption(f"{d['description']} | Ranking score: {score:.3f}")
                with st.expander('Extracted text and dates'):
                    st.write(d.get('content_dates',[])); st.text(d.get('ocr_text','Not indexed'))
                if d['media_type']=='image': st.image(data)
                else: st.video(data,format='video/mp4')
                st.download_button('Download',data,file_name=d['filename'],key='dl'+str(oid))
                if st.checkbox('Confirm deletion',key='confirm'+str(oid)) and st.button('Delete',key='del'+str(oid)):
                    db.media_metadata.delete_one({'_id':oid}); fs.delete(d['gridfs_id']); st.rerun()
with p:
    q=st.text_input('Benchmark query',value='red car')
    if st.button('Compare search methods'):
        try:
            enc=model(); rows=[]
            for m in ['Metadata','Semantic','Hybrid']:
                runs=[search(db,enc,q,m,5) for _ in range(3)]
                rows.append({'Method':m,'Mean search ms':round(sum(x[1] for x in runs)/3,2),'Top results':', '.join(d['filename'] for _,d in runs[-1][0])})
            st.table(rows)
        except Exception as e: st.error(str(e))
