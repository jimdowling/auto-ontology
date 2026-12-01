// SPDX-FileCopyrightText: Copyright (c) 2024-2026, NVIDIA CORPORATION & AFFILIATES.
// All rights reserved.
// SPDX-License-Identifier: Apache-2.0

import { useCallback, useEffect, useRef, useState } from 'react';
import { Spinner } from '@/common/Spinner';
import { useLocation, useNavigate, useSearchParams } from 'react-router';
import { useChat } from '@/lib/useChat';
import { analyses } from '@/api/analyses';
import type { CustomAnalysis } from '@/types/analysis';
import type { ChatMessage, Conversation } from '@/types/chat';
import {
	conversationsApi,
	toConversation,
	type ConversationSummary,
	type ConversationDetail,
} from '@/api/conversations';
import { semanticCompilationApi } from '@/api/settings';
import { ChatSidebar } from './ChatSidebar';
import { MessageList } from './MessageList';
import { ChatInput } from './ChatInput';
import { DatabaseSelect } from './DatabaseSelect';
import { SemanticNotReady } from './SemanticNotReady';
import { StartingQuestions } from './StartingQuestions';

/** The answer to a starting question, from its saved query's rows. */
const savedQueryAnswer = async (question: CustomAnalysis): Promise<ChatMessage> => {
	const res = await analyses.run(question.id);
	const base = { id: `saved-${question.id}-${Date.now()}`, role: 'assistant' as const };
	if (res.error) {
		return {
			...base,
			content: `The semantic layer did not answer: ${res.message ?? 'unknown error'}`,
			timestamp: Date.now(),
		};
	}
	const { saved_query, semantic_project, rows, truncated, sources } = res.data;
	return {
		...base,
		content:
			`Answered by the saved query \`${saved_query}\` of the semantic project ` +
			`\`${semantic_project}\`` +
			(rows.length === 0 ? ', which returned no rows.' : '.') +
			(truncated ? ` Only the first ${rows.length} rows are shown.` : ''),
		sqlResponse: rows.length > 0 ? JSON.stringify(rows) : undefined,
		sources,
		timestamp: Date.now(),
	};
};

export const ChatView = () => {
	const navigate = useNavigate();
	const { pathname } = useLocation();
	const [searchParams] = useSearchParams();
	const rawFocus = searchParams.get('focus');
	const focusId = rawFocus != null && rawFocus.trim() !== '' ? rawFocus.trim() : null;

	const [activeConvId, setActiveConvId] = useState<string | null>(focusId);
	const [sidebarOpen, setSidebarOpen] = useState(false);
	const [conversations, setConversations] = useState<Conversation[]>([]);
	const [sidebarLoading, setSidebarLoading] = useState(true);
	const [messageListLoading, setMessageListLoading] = useState<boolean>(focusId != null);
	// null = still checking; false = semantic layer missing (block the chat area).
	const [semanticReady, setSemanticReady] = useState<boolean | null>(null);
	// The database questions are scoped to; null asks every database.
	const [database, setDatabase] = useState<string | null>(null);
	const [runningSavedQuery, setRunningSavedQuery] = useState(false);
	const loadedFocusRef = useRef<string | null>(null);

	const {
		messages,
		setMessages,
		steps,
		liveSql,
		isLoading,
		sendMessage,
		resumeIfRunning,
		stopGeneration,
		clearConversation,
	} = useChat();

	const updateFocusInUrl = useCallback(
		(id: string | null) => {
			const params = new URLSearchParams(searchParams.toString());
			if (id) {
				params.set('focus', id);
			} else {
				params.delete('focus');
			}
			const query = params.toString();
			navigate(query ? `${pathname}?${query}` : pathname, { replace: true });
		},
		[navigate, pathname, searchParams],
	);

	const refreshConversations = useCallback(async () => {
		try {
			const summaries = await conversationsApi.list();
			setConversations(
				summaries.map((s: ConversationSummary) => ({
					id: s.id,
					title: s.title || 'New conversation',
					messages: [],
					createdAt: new Date(s.created_at).getTime(),
				})),
			);
		} catch {
			// ignore fetch errors
		}
	}, []);

	useEffect(() => {
		setSidebarLoading(true);
		refreshConversations().finally(() => setSidebarLoading(false));

		semanticCompilationApi
			.getStatus()
			.then((res) => setSemanticReady(res.calculated))
			.catch(() => setSemanticReady(false));
	}, [refreshConversations]);

	useEffect(() => {
		if (!focusId) {
			loadedFocusRef.current = null;
			setMessageListLoading(false);
			return;
		}
		if (loadedFocusRef.current === focusId) return;
		loadedFocusRef.current = focusId;
		clearConversation();

		let active = true;
		setMessageListLoading(true);
		conversationsApi
			.get(focusId)
			.then((detail: ConversationDetail) => {
				if (!active) return;
				const conv = toConversation(detail);
				setActiveConvId(detail.id);
				setMessages(conv.messages);
				resumeIfRunning(detail.id);
			})
			.catch(() => {
				if (!active) return;
				loadedFocusRef.current = null;
				updateFocusInUrl(null);
			})
			.finally(() => {
				if (active) setMessageListLoading(false);
			});
		return () => {
			active = false;
		};
	}, [focusId, setMessages, resumeIfRunning, clearConversation, updateFocusInUrl]);

	const handleNewChat = useCallback(async () => {
		clearConversation();
		setActiveConvId(null);
		setSidebarOpen(false);
		loadedFocusRef.current = null;
		updateFocusInUrl(null);
		await refreshConversations();
	}, [clearConversation, refreshConversations, updateFocusInUrl]);

	const handleSelectConversation = useCallback(
		async (id: string) => {
			if (id === activeConvId) {
				setSidebarOpen(false);
				updateFocusInUrl(id);
				return;
			}

			clearConversation();
			setMessageListLoading(true);
			try {
				const detail: ConversationDetail = await conversationsApi.get(id);
				const conv = toConversation(detail);
				loadedFocusRef.current = id;
				setActiveConvId(id);
				setMessages(conv.messages);
				resumeIfRunning(id);
				setSidebarOpen(false);
				updateFocusInUrl(id);
			} catch {
				// ignore fetch errors
			} finally {
				setMessageListLoading(false);
			}
		},
		[activeConvId, setMessages, resumeIfRunning, clearConversation, updateFocusInUrl],
	);

	const handleRename = useCallback(
		async (id: string, title: string) => {
			try {
				await conversationsApi.rename(id, title);
				await refreshConversations();
			} catch {
				// ignore
			}
		},
		[refreshConversations],
	);

	const handleDelete = useCallback(
		async (id: string) => {
			try {
				await conversationsApi.delete(id);
				if (activeConvId === id) {
					clearConversation();
					setActiveConvId(null);
					loadedFocusRef.current = null;
					updateFocusInUrl(null);
				}
				await refreshConversations();
			} catch {
				// ignore
			}
		},
		[activeConvId, clearConversation, refreshConversations, updateFocusInUrl],
	);

	const handleSend = useCallback(
		async (text: string): Promise<boolean> => {
			let convId = activeConvId;
			if (!convId) {
				try {
					const title = text.slice(0, 50) || 'New conversation';
					const created = await conversationsApi.create(title);
					convId = created.id;
					loadedFocusRef.current = convId;
					setActiveConvId(convId);
					updateFocusInUrl(convId);
					refreshConversations();
				} catch {
					return false;
				}
			}
			return sendMessage(text, convId, database);
		},
		[activeConvId, sendMessage, refreshConversations, updateFocusInUrl, database],
	);

	// Not a chat turn: the transcript shows it, the conversation does not keep it.
	const handlePickQuestion = useCallback(
		async (question: CustomAnalysis) => {
			setMessages((prev) => [
				...prev,
				{
					id: `asked-${question.id}-${Date.now()}`,
					role: 'user',
					content: question.structured_query?.question ?? question.name,
					timestamp: Date.now(),
				},
			]);
			setRunningSavedQuery(true);
			const answer = await savedQueryAnswer(question);
			setRunningSavedQuery(false);
			setMessages((prev) => [...prev, answer]);
		},
		[setMessages],
	);

	return (
		<div className="flex h-full bg-white dark:bg-zinc-950">
			<ChatSidebar
				conversations={conversations}
				activeId={activeConvId}
				onSelect={handleSelectConversation}
				onNewChat={handleNewChat}
				onRename={handleRename}
				onDelete={handleDelete}
				isOpen={sidebarOpen}
				onToggle={() => setSidebarOpen((o) => !o)}
				sidebarLoading={sidebarLoading}
			/>

			<main className="flex min-w-0 flex-1 flex-col">
				{semanticReady == null ? (
					<div className="flex flex-1 items-center justify-center">
						<Spinner aria-label="Checking semantic layer" className="h-10 w-10" />
					</div>
				) : !semanticReady ? (
					<SemanticNotReady />
				) : (
					<>
						<div className="flex justify-end border-b border-zinc-200 px-4 py-2 dark:border-zinc-800">
							<DatabaseSelect value={database} onChange={setDatabase} />
						</div>

						<MessageList
							messages={messages}
							isLoading={isLoading || runningSavedQuery}
							steps={steps}
							liveSql={liveSql}
							messageListLoading={messageListLoading}
							starter={
								database != null ? (
									<StartingQuestions
										database={database}
										disabled={isLoading || runningSavedQuery}
										onPick={(question) => void handlePickQuestion(question)}
									/>
								) : undefined
							}
						/>

						<ChatInput
							onSend={handleSend}
							onStop={stopGeneration}
							isLoading={isLoading}
						/>
					</>
				)}
			</main>
		</div>
	);
};
