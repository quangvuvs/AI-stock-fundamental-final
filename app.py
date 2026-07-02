from __future__ import annotations
import io
from concurrent.futures import ThreadPoolExecutor, as_completed
import time
import pandas as pd
import streamlit as st
from core.data_loader import load_symbols, get_price_data
from core.indicators import add_indicators
from core.scoring import analyze_df, ai_comment
from core.charts import candlestick, score_bar, heatmap
from core.fundamental import build_fundamental_row

st.set_page_config(page_title='FireAnt AI Pro', page_icon='📈', layout='wide')

st.markdown('''
<style>
.stApp{background:linear-gradient(135deg,#f8fbff 0%,#eef7ff 55%,#f4fff8 100%); color:#0f172a}.block-container{padding-top:1.2rem;max-width:1500px}h1,h2,h3{font-weight:900!important;color:#0f172a!important}.pro-card{background:white;border:1px solid #dbeafe;border-radius:26px;padding:24px;box-shadow:0 16px 40px rgba(15,23,42,.08);margin-bottom:16px}.soft{background:#f8fafc;border:1px solid #e2e8f0;border-radius:20px;padding:18px}.good{background:#ecfdf5;border-left:8px solid #22c55e}.bad{background:#fef2f2;border-left:8px solid #ef4444}.warn{background:#fffbeb;border-left:8px solid #f59e0b}.stButton>button{border-radius:14px;border:none;background:linear-gradient(90deg,#2563eb,#06b6d4);color:white;font-weight:800;padding:.65rem 1.2rem}.stDownloadButton>button{border-radius:14px;background:#16a34a;color:white;border:none;font-weight:800}div[data-testid='metric-container']{background:white;border:1px solid #dbeafe;border-radius:20px;padding:18px;box-shadow:0 10px 24px rgba(2,6,23,.06)}
</style>
''', unsafe_allow_html=True)

st.title('📈 FireAnt AI Pro Việt Nam - Có Phân Tích Cơ Bản')
st.caption('✅ BẢN FUNDAMENTAL: đã thêm tab 📊 Phân tích cơ bản và điểm Fundamental vào AI Composite. Tín hiệu chỉ để tham khảo.')

symbols = load_symbols()
with st.sidebar:
    st.header('⚙️ Cấu hình')
    symbol = st.selectbox('Mã cổ phiếu phân tích', symbols, index=symbols.index('FPT') if 'FPT' in symbols else 0)
    selected = st.multiselect('Danh sách mã để lọc', symbols, default=[s for s in ['FPT','HPG','VCB','SSI','MWG','DGC'] if s in symbols])
    days = st.slider('Dữ liệu lịch sử', 260, 1600, 900)
    max_scan = st.slider('Giới hạn số mã quét', 5, 300, 50)
    scan_threads = st.slider('Số luồng quét song song', 1, 12, 6)
    fast_scan = st.checkbox('Quét nhanh: bỏ lấy cơ bản online khi lọc', value=True)
    min_price = st.number_input('Giá tối thiểu', value=1.0)
    min_vol = st.number_input('Thanh khoản tối thiểu', value=0)
    min_comp = st.slider('AI Composite tối thiểu', 0, 100, 30)
    allow_mock = st.checkbox('Dùng dữ liệu mô phỏng nếu vnstock thiếu dữ liệu', value=True)
    run_scan = st.button('🚀 Chạy bộ lọc AI')


def analyze_symbol(sym: str, include_fundamental: bool = True):
    raw = get_price_data(sym, days=days, allow_mock=allow_mock)
    if raw.empty or len(raw) < 220: return None, raw
    df = add_indicators(raw).dropna()
    row = analyze_df(sym, df, include_fundamental=include_fundamental)
    return row, df

row, chart_df = analyze_symbol(symbol)

tabs = st.tabs(['📈 Phân tích mã','🔎 Bộ lọc AI','🐳 Dòng tiền cá mập','🧩 Wyckoff VSA','📊 PHÂN TÍCH CƠ BẢN','🤖 AI Coach','⚙️ 4 Module Pro','📚 Hướng dẫn'])

with tabs[0]:
    st.header(f'📈 Phân tích mã {symbol}')
    if row is None:
        st.warning('Chưa đủ dữ liệu để phân tích mã này. Hãy tăng dữ liệu lịch sử hoặc bật dữ liệu mô phỏng.')
    else:
        c1,c2,c3,c4,c5 = st.columns(5)
        c1.metric('Giá', row['Giá']); c2.metric('Composite', f"{row['Composite']}/100"); c3.metric('Smart Money', f"{row['Smart Money']}/100"); c4.metric('Fundamental', f"{row.get('Fundamental',0)}/100"); c5.metric('Dòng tiền', row['Dòng tiền'])
        st.plotly_chart(candlestick(chart_df, symbol), use_container_width=True, key=f'price_{symbol}')
        st.info(ai_comment(row))

scan_results = []
if run_scan:
    base = selected[:max_scan] if selected else symbols[:max_scan]
    include_fundamental_scan = not fast_scan
    prog = st.progress(0)
    status = st.empty()
    errors = []
    t0 = time.time()

    def _scan_worker(sym: str):
        try:
            r, _ = analyze_symbol(sym, include_fundamental=include_fundamental_scan)
            if r and r['Giá'] >= min_price and r['Vol'] >= min_vol and r['Composite'] >= min_comp:
                r['AI nhận xét'] = ai_comment(r)
                return r, None
            return None, None
        except Exception as e:
            return None, f'{sym}: {e}'

    max_workers = max(1, min(int(scan_threads), len(base)))
    done = 0
    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        futures = {executor.submit(_scan_worker, s): s for s in base}
        for fut in as_completed(futures):
            done += 1
            sym = futures[fut]
            status.write(f'Đã quét {done}/{len(base)} mã | Đang xử lý: {sym} | {max_workers} luồng')
            r, err = fut.result()
            if r is not None:
                scan_results.append(r)
            if err:
                errors.append(err)
            prog.progress(done / len(base))

    status.success(f'Hoàn tất quét {len(base)} mã trong {time.time()-t0:.1f} giây. Tìm thấy {len(scan_results)} mã đạt điều kiện.')
    st.session_state['scan_df'] = pd.DataFrame(scan_results).sort_values('Composite', ascending=False) if scan_results else pd.DataFrame()
    st.session_state['scan_errors'] = errors

scan_df = st.session_state.get('scan_df', pd.DataFrame())

with tabs[1]:
    st.header('🔎 Bộ lọc AI')
    st.caption('Bấm “Chạy bộ lọc AI” ở sidebar. Nên test 20–50 mã trước, sau đó tăng dần.')
    if scan_df.empty:
        st.info('Chưa có kết quả lọc. Hãy bấm Chạy bộ lọc AI hoặc giảm điều kiện lọc.')
    else:
        st.dataframe(scan_df, use_container_width=True, height=560)
        buf = io.BytesIO(); scan_df.to_excel(buf, index=False)
        st.download_button('⬇️ Tải Excel', buf.getvalue(), 'ket_qua_ai.xlsx')
        st.plotly_chart(heatmap(scan_df), use_container_width=True, key='heatmap_ai')
        errs = st.session_state.get('scan_errors', [])
        if errs:
            with st.expander(f'Xem {len(errs)} lỗi khi quét'):
                st.write(errs[:50])

with tabs[2]:
    st.header('🐳 Dòng tiền cá mập')
    if scan_df.empty:
        st.info('Chưa có dữ liệu quét. Hãy chạy Bộ lọc AI trước.')
    else:
        money_in = scan_df[scan_df['Dòng tiền'].eq('DÒNG TIỀN LỚN VÀO')]
        money_out = scan_df[scan_df['Dòng tiền'].eq('DÒNG TIỀN LỚN RÚT')]
        candidate = scan_df.sort_values(['Smart Money','GTGD/GTGD20','Vol/Vol20'], ascending=False).head(20)
        st.subheader('🟢 Dòng tiền lớn vào')
        st.dataframe(money_in if not money_in.empty else candidate, use_container_width=True, height=320)
        st.subheader('🔴 Dòng tiền lớn rút')
        st.dataframe(money_out, use_container_width=True, height=260)
        st.caption('Nếu bảng rút trống nghĩa là chưa có mã đạt điều kiện rút tiền lớn trong nhóm đang quét.')

with tabs[3]:
    st.header(f'🧩 Wyckoff VSA - {symbol}')
    if row is None:
        st.warning('Chưa đủ dữ liệu Wyckoff/VSA.')
    else:
        st.markdown(f"""<div class='pro-card'><h2>{row['Pha Wyckoff']}</h2><p>{row['Ghi chú Wyckoff']}</p><b>Wyckoff Score:</b> {row['Wyckoff']}/100</div>""", unsafe_allow_html=True)
        recent = chart_df.tail(10)[['time','close','volume','mfi','rsi','ret_5d']].copy()
        recent['time'] = recent['time'].dt.strftime('%d/%m/%Y')
        st.dataframe(recent, use_container_width=True)

with tabs[4]:
    st.header(f'📊 Phân tích cơ bản - {symbol}')
    if row is None:
        st.warning('Chưa đủ dữ liệu giá để kết hợp phân tích cơ bản.')
    else:
        fund = build_fundamental_row(symbol, price=row.get('Giá'), allow_mock=True)
        f1,f2,f3,f4,f5 = st.columns(5)
        f1.metric('Fundamental', f"{fund.get('Fundamental Score', 0)}/100")
        f2.metric('P/E', fund.get('P/E', 'N/A'))
        f3.metric('P/B', fund.get('P/B', 'N/A'))
        f4.metric('ROE', f"{fund.get('ROE %', 'N/A')}%")
        f5.metric('Ngành', fund.get('Ngành', 'Khác'))
        st.info(fund.get('AI nhận xét cơ bản', ''))
        show_cols = ['Mã','Ngành','Nguồn dữ liệu','P/E','P/B','EPS','ROE %','ROA %','Nợ/Vốn chủ','Tăng trưởng doanh thu %','Tăng trưởng LNST %','Biên lợi nhuận gộp %','Biên lợi nhuận ròng %','Fundamental Score','Lý do cơ bản']
        st.dataframe(pd.DataFrame([{k: fund.get(k) for k in show_cols}]), use_container_width=True)
        st.markdown('''
        <div class='soft'>
        <b>Cách đọc:</b><br>
        • Fundamental Score trên 70: nền tảng cơ bản tốt.<br>
        • 55-70: cơ bản khá, cần dòng tiền và xu hướng xác nhận.<br>
        • Dưới 55: chỉ nên theo dõi nếu có câu chuyện riêng hoặc kỹ thuật rất mạnh.<br>
        <span class='small'>Lưu ý: Nếu vnstock không trả được dữ liệu cơ bản, app sẽ dùng bộ ước tính mô phỏng để dashboard không trống.</span>
        </div>
        ''', unsafe_allow_html=True)

with tabs[5]:
    st.header('🤖 AI Coach')
    if row is None:
        st.info('Chọn mã có đủ dữ liệu để AI Coach phân tích.')
    else:
        klass = 'good' if row['Composite'] >= 70 else 'warn' if row['Composite'] >= 50 else 'bad'
        st.markdown(f"""<div class='pro-card {klass}'><h2>AI Score: {row['Composite']}/100 | Xác suất T+5: {row['Xác suất T+5 %']}%</h2><p>{ai_comment(row)}</p></div>""", unsafe_allow_html=True)
        c1,c2,c3,c4,c5 = st.columns(5)
        c1.metric('Vùng mua', row['Vùng mua']); c2.metric('Cắt lỗ', row['Cắt lỗ']); c3.metric('Target 1', row['Target 1']); c4.metric('Target 2', row['Target 2']); c5.metric('Pha', row['Pha Wyckoff'])
        q = st.text_input('Hỏi nhanh AI Coach', placeholder='Ví dụ: Có nên mua FPT không?')
        if q:
            st.success(ai_comment(row) + ' Luôn kiểm tra VNINDEX, ngành và quản trị vốn trước khi quyết định.')

with tabs[6]:
    st.header('⚙️ 4 Module Pro - Bảng điều khiển tổng hợp')
    if row is None:
        st.warning('Chưa đủ dữ liệu.')
    else:
        m1,m2,m3,m4,m5 = st.columns(5)
        m1.metric('1. Technical Sync', f"{row['Technical']}/100")
        m2.metric('2. Smart Money', f"{row['Smart Money']}/100")
        m3.metric('3. Wyckoff VSA', f"{row['Wyckoff']}/100")
        m4.metric('4. Fundamental', f"{row.get('Fundamental',0)}/100")
        m5.metric('5. AI Composite', f"{row['Composite']}/100")
        st.plotly_chart(score_bar(row), use_container_width=True, key=f'scorebar_{symbol}')
        st.markdown(f"""<div class='pro-card'><h3>Kết luận</h3><p>{ai_comment(row)}</p><p><b>Dòng tiền:</b> {row['Dòng tiền']} | <b>Ngành:</b> {row.get('Ngành','Khác')} | <b>Fundamental:</b> {row.get('Fundamental',0)}/100 | <b>RSI:</b> {row['RSI']} | <b>MFI:</b> {row['MFI']} | <b>Vol/Vol20:</b> {row['Vol/Vol20']}</p></div>""", unsafe_allow_html=True)

with tabs[7]:
    st.header('📚 Hướng dẫn')
    st.markdown('''
    **Quy trình sử dụng:**
    1. Chọn mã ở sidebar để xem phân tích chi tiết.
    2. Chọn danh sách mã và bấm **Chạy bộ lọc AI**.
    3. Xem tab **Dòng tiền cá mập** để tìm mã có dòng tiền lớn.
    4. Xem **Phân tích cơ bản** để đánh giá P/E, P/B, EPS, ROE, tăng trưởng.
    5. Xem **4 Module Pro** để đánh giá đồng pha kỹ thuật, dòng tiền, Wyckoff và cơ bản trước khi ra quyết định.

    **Lưu ý:** Đây là công cụ hỗ trợ phân tích, không phải khuyến nghị đầu tư.
    ''')
