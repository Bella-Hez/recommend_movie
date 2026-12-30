*** Settings ***
Documentation     영화 추천 화면 테스트. 실행: uv run robot -d results e2e/ui.robot
Library           Process
Library           RequestsLibrary
Library           SeleniumLibrary    timeout=15s
Suite Setup       서버와 브라우저를 켠다
Suite Teardown    서버와 브라우저를 끈다
Test Setup        추천 화면을 연다    ${APP}

*** Variables ***
${BROWSER}        chrome
${API}            http://127.0.0.1:8100
${APP}            http://127.0.0.1:8601
${APP_NO_API}     http://127.0.0.1:8602
${SEARCH}         css:[data-testid="stMultiSelect"] input[role="combobox"]
${OPTION}         css:[role="option"]
${PICKED}         css:.react-aria-ComboBox [data-testid="stMultiSelectTagsContainer"]
${SLIDER}         css:[data-testid="stSlider"] input[type="range"]
${BUTTON}         css:[data-testid="stBaseButton-primary"]
${RESULT}         css:[data-testid="stMain"] ol li

*** Test Cases ***
UI-01 영화를 고르지 않으면 추천 받기를 누를 수 없다
    Element Should Be Disabled    ${BUTTON}

UI-02 해리 포터 3편을 고르면 나머지 시리즈가 추천된다
    영화를 고른다    Harry Potter and the Sorcerer's Stone
    영화를 고른다    Harry Potter and the Chamber of Secrets
    영화를 고른다    Harry Potter and the Prisoner of Azkaban
    추천을 받는다
    추천 개수가 맞는지 본다    10
    추천에 있어야 한다    Harry Potter and the Goblet of Fire
    추천에 있어야 한다    Harry Potter and the Order of the Phoenix
    추천에 있어야 한다    Harry Potter and the Half-Blood Prince
    추천에 있어야 한다    Harry Potter and the Deathly Hallows: Part 1
    추천에 있어야 한다    Harry Potter and the Deathly Hallows: Part 2

UI-03 고른 영화는 추천에 다시 나오지 않는다
    영화를 고른다    Harry Potter and the Chamber of Secrets
    추천을 받는다
    추천에 없어야 한다    Harry Potter and the Chamber of Secrets

UI-04 추천 개수를 5로 바꾸면 5편만 나온다
    영화를 고른다    Harry Potter and the Chamber of Secrets
    추천 개수를 가장 작게 바꾼다
    추천을 받는다
    추천 개수가 맞는지 본다    5

UI-05 추천 API가 꺼져 있으면 안내 문구가 나온다
    [Setup]    Go To    ${APP_NO_API}
    Wait Until Page Contains    추천 API에 연결할 수 없어요

*** Keywords ***
서버와 브라우저를 켠다
    Start Process    python    -m    uvicorn    movierec.api:app    --port    8100
    ...    stdout=${OUTPUT DIR}/api.log    stderr=STDOUT
    화면 서버를 켠다    8601    ${API}
    화면 서버를 켠다    8602    http://127.0.0.1:8199
    켜질 때까지 기다린다    ${API}/health
    켜질 때까지 기다린다    ${APP}/_stcore/health
    켜질 때까지 기다린다    ${APP_NO_API}/_stcore/health
    Open Browser    about:blank    ${BROWSER}
    Set Window Size    1200    1000

화면 서버를 켠다
    [Arguments]    ${port}    ${api_url}
    Start Process    python    -m    streamlit    run    app/streamlit_app.py
    ...    --server.port    ${port}    --server.headless    true
    ...    env:API_URL=${api_url}    stdout=${OUTPUT DIR}/app_${port}.log    stderr=STDOUT

켜질 때까지 기다린다
    [Arguments]    ${url}
    Wait Until Keyword Succeeds    60s    1s    GET    ${url}

서버와 브라우저를 끈다
    Close All Browsers
    Terminate All Processes

추천 화면을 연다
    [Arguments]    ${url}
    Go To    ${url}
    Wait Until Element Is Visible    ${BUTTON}

영화를 고른다
    [Arguments]    ${title}
    Input Text    ${SEARCH}    ${title}
    Wait Until Element Contains    ${OPTION}    ${title}
    Press Keys    None    ENTER
    Wait Until Element Contains    ${PICKED}    ${title}
    Press Keys    None    ESCAPE
    Wait Until Page Does Not Contain Element    ${OPTION}

추천 개수를 가장 작게 바꾼다
    Set Focus To Element    ${SLIDER}
    Press Keys    None    HOME
    Wait Until Element Contains    css:[data-testid="stSliderThumbValue"]    5

추천을 받는다
    Wait Until Element Is Enabled    ${BUTTON}
    Click Element    ${BUTTON}
    Wait Until Page Contains    이런 영화는 어때요?

추천 개수가 맞는지 본다
    [Arguments]    ${count}
    Wait Until Page Contains Element    ${RESULT}    limit=${count}

추천에 있어야 한다
    [Arguments]    ${title}
    ${titles}=    추천 목록을 읽는다
    Should Contain    ${titles}    ${title}

추천에 없어야 한다
    [Arguments]    ${title}
    ${titles}=    추천 목록을 읽는다
    Should Not Contain    ${titles}    ${title}

추천 목록을 읽는다
    @{items}=    Get WebElements    ${RESULT}
    ${titles}=    Evaluate    "\\n".join(item.text for item in $items)
    RETURN    ${titles}
