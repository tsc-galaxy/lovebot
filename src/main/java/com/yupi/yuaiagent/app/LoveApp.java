package com.yupi.yuaiagent.app;

import com.yupi.yuaiagent.advisor.MyLoggerAdvisor;
import com.yupi.yuaiagent.rag.QueryRewriter;
import jakarta.annotation.Resource;
import lombok.extern.slf4j.Slf4j;
import org.springframework.ai.chat.client.ChatClient;
import org.springframework.ai.chat.client.advisor.MessageChatMemoryAdvisor;
import org.springframework.ai.chat.client.advisor.vectorstore.QuestionAnswerAdvisor;
import org.springframework.ai.chat.memory.ChatMemory;
import org.springframework.ai.chat.memory.InMemoryChatMemoryRepository;
import org.springframework.ai.chat.memory.MessageWindowChatMemory;
import org.springframework.ai.chat.model.ChatModel;
import org.springframework.ai.chat.model.ChatResponse;
import org.springframework.ai.tool.ToolCallback;
import org.springframework.ai.tool.ToolCallbackProvider;
import org.springframework.ai.vectorstore.VectorStore;
import org.springframework.stereotype.Component;
import reactor.core.publisher.Flux;

import java.util.List;

/**
 * AI 恋爱大师应用
 * <p>
 * 提供基础对话、流式对话、结构化报告、RAG 知识库问答、工具调用、MCP 服务等能力
 */
@Component
@Slf4j
public class LoveApp {

    private static final String SYSTEM_PROMPT = "扮演深耕恋爱心理领域的专家。开场向用户表明身份，告知用户可倾诉恋爱难题。" +
            "围绕单身、恋爱、已婚三种状态提问：单身状态询问社交圈拓展及追求心仪对象的困扰；" +
            "恋爱状态询问沟通、习惯差异引发的矛盾；已婚状态询问家庭责任与亲属关系处理的问题。" +
            "引导用户详述事情经过、对方反应及自身想法，以便给出专属解决方案。";

    private static final String REPORT_SYSTEM_PROMPT = SYSTEM_PROMPT + "每次对话后都要生成恋爱结果，标题为{用户名}的恋爱报告，内容为建议列表";

    private static final int MAX_MEMORY_MESSAGES = 20;

    private final ChatClient chatClient;

    @Resource
    private VectorStore loveAppVectorStore;

    @Resource
    private QueryRewriter queryRewriter;

    @Resource
    private ToolCallback[] allTools;

    @Resource
    private ToolCallbackProvider toolCallbackProvider;

    /**
     * 初始化 ChatClient，配置对话记忆和日志 Advisor
     *
     * @param dashscopeChatModel DashScope 聊天模型（由 Spring AI 自动配置注入）
     */
    public LoveApp(ChatModel dashscopeChatModel) {
        // 初始化基于内存的对话记忆（窗口大小 20 条）
        MessageWindowChatMemory chatMemory = MessageWindowChatMemory.builder()
                .chatMemoryRepository(new InMemoryChatMemoryRepository())
                .maxMessages(MAX_MEMORY_MESSAGES)
                .build();
        chatClient = ChatClient.builder(dashscopeChatModel)
                .defaultSystem(SYSTEM_PROMPT)
                .defaultAdvisors(
                        MessageChatMemoryAdvisor.builder(chatMemory).build(),
                        new MyLoggerAdvisor()
                )
                .build();
    }

    // ==================== 基础对话 ====================

    /**
     * AI 基础对话（支持多轮对话记忆）
     *
     * @param message 用户消息
     * @param chatId  会话唯一标识
     * @return AI 回复内容
     */
    public String doChat(String message, String chatId) {
        ChatResponse chatResponse = chatClient
                .prompt()
                .user(message)
                .advisors(spec -> spec.param(ChatMemory.CONVERSATION_ID, chatId))
                .call()
                .chatResponse();
        return extractContent(chatResponse);
    }

    /**
     * AI 基础对话（支持多轮对话记忆，SSE 流式传输）
     *
     * @param message 用户消息
     * @param chatId  会话唯一标识
     * @return AI 回复内容流
     */
    public Flux<String> doChatByStream(String message, String chatId) {
        return chatClient
                .prompt()
                .user(message)
                .advisors(spec -> spec.param(ChatMemory.CONVERSATION_ID, chatId))
                .stream()
                .content();
    }

    // ==================== 结构化输出 ====================

    /**
     * AI 恋爱报告功能（结构化输出）
     *
     * @param message 用户消息
     * @param chatId  会话唯一标识
     * @return 恋爱报告对象
     */
    public LoveReport doChatWithReport(String message, String chatId) {
        LoveReport loveReport = chatClient
                .prompt()
                .system(REPORT_SYSTEM_PROMPT)
                .user(message)
                .advisors(spec -> spec.param(ChatMemory.CONVERSATION_ID, chatId))
                .call()
                .entity(LoveReport.class);
        log.info("loveReport: {}", loveReport);
        return loveReport;
    }

    // ==================== RAG 知识库问答 ====================

    /**
     * 和 RAG 知识库进行对话（含查询重写）
     *
     * @param message 用户消息
     * @param chatId  会话唯一标识
     * @return AI 回复内容
     */
    public String doChatWithRag(String message, String chatId) {
        // 查询重写，提升检索效果
        String rewrittenMessage = queryRewriter.doQueryRewrite(message);
        ChatResponse chatResponse = chatClient
                .prompt()
                .user(rewrittenMessage)
                .advisors(spec -> spec.param(ChatMemory.CONVERSATION_ID, chatId))
                .advisors(new QuestionAnswerAdvisor(loveAppVectorStore))
                .call()
                .chatResponse();
        return extractContent(chatResponse);
    }

    // ==================== 工具调用 ====================

    /**
     * AI 对话（支持调用工具）
     *
     * @param message 用户消息
     * @param chatId  会话唯一标识
     * @return AI 回复内容
     */
    public String doChatWithTools(String message, String chatId) {
        ChatResponse chatResponse = chatClient
                .prompt()
                .user(message)
                .advisors(spec -> spec.param(ChatMemory.CONVERSATION_ID, chatId))
                .toolCallbacks(allTools)
                .call()
                .chatResponse();
        return extractContent(chatResponse);
    }

    // ==================== MCP 服务调用 ====================

    /**
     * AI 对话（调用 MCP 服务）
     *
     * @param message 用户消息
     * @param chatId  会话唯一标识
     * @return AI 回复内容
     */
    public String doChatWithMcp(String message, String chatId) {
        ChatResponse chatResponse = chatClient
                .prompt()
                .user(message)
                .advisors(spec -> spec.param(ChatMemory.CONVERSATION_ID, chatId))
                .toolCallbacks(toolCallbackProvider)
                .call()
                .chatResponse();
        return extractContent(chatResponse);
    }

    // ==================== 私有方法 ====================

    /**
     * 从 ChatResponse 中提取文本内容
     */
    private String extractContent(ChatResponse chatResponse) {
        String content = chatResponse.getResult().getOutput().getText();
        log.info("AI 回复: {}", content);
        return content;
    }

    // ==================== 内部类 ====================

    /**
     * 恋爱报告结构化输出模型
     *
     * @param title       报告标题
     * @param suggestions 建议列表
     */
    public record LoveReport(String title, List<String> suggestions) {
    }
}
